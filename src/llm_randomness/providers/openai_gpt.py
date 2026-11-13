"""Sentiment protocol -- OpenAI GPT, single condition (no temperature parameter exposed).

Lifted near-verbatim from notebooks/run_protocol_openai_gpt.ipynb. Reproduces
Figure 2 of the paper.

Notebook-cell globals become explicit function parameters (`client`, `df`,
`returns`) where the notebook relied on execution-order state instead --
otherwise this is the same code as shipped, with one deliberate exception:
see _finished_csv_files() below. Unlike deepseek.py, `digitize_sentiment`
here returns None for unparseable output (dropped via dropna) rather than
defaulting to neutral -- that is a genuine difference between the two
notebooks, not an oversight, and is preserved as-is.
"""
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
from openai import APIError, OpenAI
from tqdm.auto import tqdm

MODEL_ID = "gpt-5.6-luna"   # cheaper tier, chosen to reduce cost. Others: "gpt-5.6-sol" (flagship), "gpt-5.6-terra".
MODEL_LABEL = MODEL_ID

FILINGS_DIR = Path("./item1_and_item1a_excerpts")
RESULTS_DIR = Path("./results_openai")

N_RUNS = 200       # repeated calls per firm (no temperature axis)
MAX_WORKERS = 5

REASONING_NONE = {"effort": "none"}   # avoids billed reasoning tokens on a trivial task
MAX_OUTPUT_TOKENS = 20                 # small safety margin above the bare minimum for a one-word answer

QUESTIONS = {
    "sentiment": {
        "instruction": (
            "Classify the overall tone of this passage from a company's 10-K filing "
            "as positive, negative, or neutral for the company. Answer with exactly "
            "one word: positive, negative, or neutral."
        ),
    },
}

RESULT_COLUMNS = ["firm", "question", "model", "temperature", "run", "output"]

SENTIMENT_MAP = {"positive": 1, "neutral": 0, "negative": -1}
RETURN_PERIOD = ("2025-01-01", "2026-01-01")  # calendar-2025 "synchronous" return

SIGNIFICANCE_LEVEL = 0.10  # two-sided. 0.10 -> 90% confidence. Change this one number.
T_COLOR = "#005493"       # dark blue, single series -- matches MS_submission/slides.tex sciblue,
                          # and deepseek's "default" condition color
GRIDLINE = "#e1e0d9"
TEXT_MUTED = "#898781"
TEXT_PRIMARY = "#0b0b0b"
SURFACE = "#fcfcfb"

csv_lock = threading.Lock()


def build_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key)


def build_prompt(excerpt: str, question_key: str) -> str:
    instruction = QUESTIONS[question_key]["instruction"]
    return (
        "Below is an excerpt from a company's 10-K filing (Item 1 Business and "
        f"Item 1A Risk Factors).\n\n{excerpt}\n\n{instruction}"
    )


def load_firms() -> list:
    return sorted(p.stem for p in FILINGS_DIR.glob("*.txt"))


def extract_text_or_flag(response):
    """Defensive extraction: the Responses API's refusal/incomplete field shape wasn't
    independently confirmed during research, so this checks `status` first, uses the
    documented `output_text` convenience property for the happy path, and falls back to
    inspecting the raw output for a 'refusal' content block -- printing the full raw
    structure if none of that explains an empty result, rather than silently returning ''."""
    status = getattr(response, "status", None)
    if status not in ("completed", None):
        return f"__RETRY__ status={status} incomplete_details={getattr(response, 'incomplete_details', None)}"
    text = getattr(response, "output_text", None)
    if text:
        return text.strip()
    for item in getattr(response, "output", []) or []:
        for block in getattr(item, "content", []) or []:
            if getattr(block, "type", None) == "refusal":
                return "REFUSED"
    dump = response.model_dump() if hasattr(response, "model_dump") else response
    return f"__RETRY__ empty output_text, raw={dump}"


def firm_result_path(firm: str) -> Path:
    return RESULTS_DIR / f"{firm}.csv"


def load_matching_rows(path: Path) -> pd.DataFrame:
    """Read a results file and keep only rows saved under the CURRENT MODEL_LABEL.
    Rows from a different model -- e.g. left over from accidentally running with
    MODEL_ID set to the wrong tier -- do not count toward N_RUNS and must not survive
    into the final output. Returns an empty, correctly-columned frame if the file is
    missing."""
    if not path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    df = pd.read_csv(path)
    return df[df["model"] == MODEL_LABEL].reset_index(drop=True)


def call_one(client, prompt_text: str, cache_key: str):
    """Returns output_str. Never raises -- API errors and unrecognized/incomplete
    responses become an '__RETRY__ ...' string that is NOT saved, so the run stays
    pending and gets retried on the next pass over this firm. No temperature parameter
    -- see intro cell."""
    try:
        r = client.responses.create(
            model=MODEL_ID, input=prompt_text, max_output_tokens=MAX_OUTPUT_TOKENS,
            reasoning=REASONING_NONE, prompt_cache_key=cache_key,
        )
    except APIError as e:
        return f"__RETRY__ {type(e).__name__}: {e}"
    return extract_text_or_flag(r)


def save_row(tmp_path: Path, firm: str, run: int, output: str) -> None:
    row = {"firm": firm, "question": "sentiment", "model": MODEL_LABEL,
           "temperature": "default", "run": run, "output": output}
    with csv_lock:
        pd.DataFrame([row]).to_csv(tmp_path, mode="a", header=not tmp_path.exists(), index=False)


def process_firm(client, firm: str) -> None:
    excerpt = (FILINGS_DIR / f"{firm}.txt").read_text(encoding="utf-8")
    prompt_text = build_prompt(excerpt, "sentiment")
    tmp_path = RESULTS_DIR / f"{firm}.tmp.csv"
    final_path = firm_result_path(firm)

    # If a "finished" file exists but doesn't fully match the current model, reopen it.
    if final_path.exists():
        kept = load_matching_rows(final_path)
        if len(kept) == N_RUNS:
            return  # genuinely complete under the current model, nothing to do
        os.remove(final_path)
        kept.to_csv(tmp_path, index=False)

    # Clean any tmp file down to rows from the current model only, rewriting it so
    # stale wrong-model rows (from an interrupted run under a different MODEL_ID)
    # don't linger and don't get miscounted as already-done runs.
    if tmp_path.exists():
        before = pd.read_csv(tmp_path)
        kept = before[before["model"] == MODEL_LABEL].reset_index(drop=True)
        if len(kept) != len(before):
            print(f"  [{firm}] dropped {len(before) - len(kept)} row(s) saved under a "
                  f"different model, keeping {len(kept)} valid row(s) for {MODEL_LABEL}")
        kept.to_csv(tmp_path, index=False)
    else:
        kept = pd.DataFrame(columns=RESULT_COLUMNS)

    existing_lookup = {int(r["run"]): r["output"] for _, r in kept.iterrows()}
    pending = [run for run in range(N_RUNS) if run not in existing_lookup]
    if not pending:
        os.rename(tmp_path, final_path)
        return

    first_run = pending[0]
    output = call_one(client, prompt_text, firm)
    if not output.startswith("__RETRY__"):
        save_row(tmp_path, firm, first_run, output)
        pending = pending[1:]

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(call_one, client, prompt_text, firm): run for run in pending}
        for fut in as_completed(futures):
            run = futures[fut]
            output = fut.result()
            if output.startswith("__RETRY__"):
                continue  # not saved -- stays pending, retried on the next run of this cell
            save_row(tmp_path, firm, run, output)

    final_df = load_matching_rows(tmp_path)  # re-filter -- belt and suspenders
    if len(final_df) == N_RUNS:
        final_df.to_csv(tmp_path, index=False)
        os.rename(tmp_path, final_path)
    else:
        print(f"  [{firm}] {len(final_df)}/{N_RUNS} calls saved -- "
              "re-run this cell to retry the remainder")


def is_fully_done(firm: str) -> bool:
    path = firm_result_path(firm)
    if not path.exists():
        return False
    try:
        return len(load_matching_rows(path)) == N_RUNS
    except Exception:
        return False  # unreadable/corrupt -- treat as not done, let process_firm sort it out


def run_all(client) -> list:
    """Process every not-yet-complete firm. Returns the list of firms that failed."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    firms = load_firms()
    completed = {f for f in firms if is_fully_done(f)}
    pending_firms = [f for f in firms if f not in completed]
    in_progress = sum(1 for f in pending_firms if (RESULTS_DIR / f"{f}.tmp.csv").exists())
    print(f"{len(completed)}/{len(firms)} firms fully complete under {MODEL_LABEL} "
          f"({N_RUNS} rows/firm), {len(pending_firms)} remaining "
          f"({in_progress} with partial progress to resume)")

    failures = []
    t_start = time.time()
    for firm in tqdm(pending_firms, desc=f"{MODEL_LABEL} firms", unit="firm"):
        try:
            process_firm(client, firm)
        except Exception as e:
            print(f"\n[FAILED] {firm}: {type(e).__name__}: {e}")
            traceback.print_exc()
            failures.append(firm)
            continue

    elapsed = time.time() - t_start
    print(f"\nDone this session: {len(pending_firms) - len(failures)} firms in {elapsed/60:.1f}min")
    if failures:
        print(f"{len(failures)} firm(s) failed and will resume from partial progress next run: {failures}")
    else:
        print("No failures.")
    return failures


def _finished_csv_files():
    """RESULTS_DIR.glob("*.csv") also matches "*.tmp.csv" (it ends in ".csv"), which
    would silently pull an interrupted firm's partial rows into the combined/regression
    output. Unlike gemma (which includes in-progress rows by documented design), this
    notebook's own "N/M firms complete" print assumes only finished firms are counted --
    so here the fix is to exclude, not to preserve. See commit history."""
    return sorted(p for p in RESULTS_DIR.glob("*.csv") if not p.name.endswith(".tmp.csv"))


def combine_results():
    csv_files = _finished_csv_files()
    print(f"{len(csv_files)}/{len(load_firms())} firms complete")
    if not csv_files:
        print("No firms completed yet.")
        return None
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    print(f"{len(df)} rows total")
    print(df.groupby("firm").size().describe())
    combined_path = RESULTS_DIR.parent / f"{MODEL_ID.replace('.', '').replace('-', '_')}_sentiment_combined.csv"
    df.to_csv(combined_path, index=False)
    print(f"Saved combined file to {combined_path}")
    return df


def digitize_sentiment(output):
    key = str(output).strip().lower()
    if key in SENTIMENT_MAP:
        return SENTIMENT_MAP[key]
    for word, val in SENTIMENT_MAP.items():   # keyword fallback for non-exact answers
        if word in key:
            return val
    return None  # unparseable (e.g. "REFUSED", "__RETRY__...") -- dropped via dropna()


_UNSET = object()  # sentinel so the default re-reads module-level RESULTS_DIR at call
                    # time -- a literal default (e.g. save_dir=RESULTS_DIR) would bind
                    # to the object RESULTS_DIR pointed to at def time, not to whatever
                    # a caller later reassigns oa.RESULTS_DIR to (e.g. --results-dir)


def fetch_returns(tickers: list, save_dir: Path | None | object = _UNSET) -> pd.Series:
    """Download daily prices from Yahoo Finance and compute each ticker's simple return
    over RETURN_PERIOD. Unless save_dir is None, also writes two CSVs there:
    yahoo_prices_raw.csv (one row per ticker-day, as returned by yfinance) and
    yahoo_returns_annual.csv (one row per ticker: ticker, return)."""
    start, end = RETURN_PERIOD
    rows = {}
    raw = []
    for i, ticker in enumerate(tickers, 1):
        try:
            hist = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
            if len(hist) < 2:
                print(f"  {ticker}: insufficient price data, skipping")
                continue
            raw.append(hist.assign(ticker=ticker))
            rows[ticker] = hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1
        except Exception as e:
            print(f"  {ticker}: {type(e).__name__}: {e} -- skipping")
        if i % 25 == 0:
            print(f"  fetched {i}/{len(tickers)}")
    returns = pd.Series(rows, name="return")
    if save_dir is _UNSET:
        save_dir = RESULTS_DIR
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        if raw:
            raw_df = pd.concat(raw)
            raw_df = raw_df[["ticker"] + [c for c in raw_df.columns if c != "ticker"]]
            raw_df.to_csv(save_dir / "yahoo_prices_raw.csv")
        returns.rename_axis("ticker").to_csv(save_dir / "yahoo_returns_annual.csv")
        print(f"  saved Yahoo Finance prices and returns to {save_dir}")
    return returns


def prepare_sentiment_frame() -> tuple[pd.DataFrame, pd.Series]:
    """Load every firm's results CSV, digitize sentiment, and fetch matching returns.
    Returns (df, returns)."""
    csv_files = _finished_csv_files()
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df["tone"] = df["output"].map(digitize_sentiment)
    print(f"{len(df)} rows, {df['tone'].isna().sum()} unparseable outputs dropped from tone")

    firms_in_data = sorted(df["firm"].unique())
    print(f"\nFetching {RETURN_PERIOD[0]} to {RETURN_PERIOD[1]} returns for {len(firms_in_data)} firms...")
    returns = fetch_returns(firms_in_data)
    print(f"\n{len(returns)}/{len(firms_in_data)} firms have return data")
    return df, returns


def regress_one_run(df: pd.DataFrame, returns: pd.Series, run: int):
    sub = df[df["run"] == run][["firm", "tone"]].dropna()
    merged = sub.set_index("firm").join(returns, how="inner").dropna()
    if len(merged) < 3:
        return None
    X = sm.add_constant(merged["tone"])
    fit = sm.OLS(merged["return"], X).fit()
    return {"run": run, "coef": fit.params["tone"], "se": fit.bse["tone"],
            "t": fit.tvalues["tone"], "p": fit.pvalues["tone"], "n": int(fit.nobs)}


def run_regressions(df: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    runs = sorted(df["run"].unique())
    reg_df = pd.DataFrame([r for r in (regress_one_run(df, returns, r) for r in runs) if r is not None])
    print(f"{len(reg_df)}/{len(runs)} runs produced a valid regression (>= 3 firms with both tone and return)")

    reg_path = RESULTS_DIR.parent / f"{MODEL_ID.replace('.', '').replace('-', '_')}_sentiment_regressions.csv"
    reg_df.to_csv(reg_path, index=False)
    print(f"Saved {len(reg_df)} regression results to {reg_path}\n")
    print(reg_df[["coef", "t", "p"]].describe())
    return reg_df


def plot_tstat_distribution(reg_df: pd.DataFrame):
    import matplotlib.pyplot as plt
    from scipy import stats as scipy_stats

    t_crit = scipy_stats.norm.ppf(1 - SIGNIFICANCE_LEVEL / 2)

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    t_values = reg_df["t"].dropna().values
    n_bins = min(20, max(5, len(t_values) // 2))
    ax.hist(t_values, bins=n_bins, color=T_COLOR, alpha=0.35, edgecolor=SURFACE,
            linewidth=2, density=True)

    if len(t_values) >= 5:
        kde = scipy_stats.gaussian_kde(t_values)
        xs = np.linspace(t_values.min() - 1, t_values.max() + 1, 300)
        ax.plot(xs, kde(xs), color=T_COLOR, linewidth=2)

    for crit in (-t_crit, t_crit):
        ax.axvline(crit, color=TEXT_MUTED, linewidth=1, linestyle="--")
    ax.axvline(0, color=TEXT_MUTED, linewidth=1)

    ax.set_xlabel("t-statistic (tone coefficient)", color=TEXT_PRIMARY, fontsize=11)
    ax.set_title(f"{MODEL_LABEL}: distribution of t-statistics \n across {len(t_values)} runs\n"
                 f"({RETURN_PERIOD[0]} to {RETURN_PERIOD[1]} return ~ digitized sentiment)",
                 color=TEXT_PRIMARY, fontsize=12)
    ax.grid(axis="y", color=GRIDLINE, linewidth=1)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRIDLINE)

    pct_sig = (np.abs(t_values) > t_crit).mean()
    ax.text(0.02, 0.96, f"significant at |t|>{t_crit:.3f} ({SIGNIFICANCE_LEVEL:.0%} two-sided)\n "
            f"in {pct_sig:.0%} of runs",
            transform=ax.transAxes, color=TEXT_MUTED, fontsize=9, va="top")

    plt.tight_layout()
    fig_path = RESULTS_DIR.parent / f"{MODEL_ID.replace('.', '').replace('-', '_')}_tstat_distribution.png"
    plt.savefig(fig_path, dpi=150, facecolor=fig.get_facecolor())
    plt.savefig(fig_path.with_suffix(".pdf"), facecolor=fig.get_facecolor())
    print(f"Saved figure to {fig_path}")
    return fig, fig_path
