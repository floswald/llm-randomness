"""Sentiment protocol -- DeepSeek, two temperature conditions.

Lifted near-verbatim from notebooks/run_protocol_deepseek.ipynb. Reproduces
Figure 3 (left) of the paper.

Notebook-cell globals become explicit function parameters (`client`, `df`,
`returns`) where the notebook relied on execution-order state instead --
otherwise this is the same code as shipped, with two deliberate exceptions:
see TOTAL_PER_FIRM and _finished_csv_files() below.
"""
import difflib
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

MODEL_ID = "deepseek-v4-pro"   # large flagship. Swap to "deepseek-v4-flash" for cheaper/smaller.
MODEL_LABEL = MODEL_ID

FILINGS_DIR = Path("./item1_and_item1a_excerpts")
RESULTS_DIR = Path("./results_deepseek")

N_RUNS = 200       # repeated calls per firm PER CONDITION (not total -- see TEMPERATURES)
TEMPERATURES = [None, 0.0]   # the two conditions: None = temperature omitted (API default),
                              # 0.0 = explicit greedy decoding.
MAX_WORKERS = 5    # concurrent API calls per firm, after the cache-warming call

# Sent on every request -- deepseek-v4-pro/flash default to thinking
# ENABLED, and thinking mode silently ignores temperature (no error). This must be
# present on every call for the two-condition design to mean anything.
THINKING_DISABLED = {"thinking": {"type": "disabled"}}

QUESTIONS = {
    "sentiment": {
        "instruction": (
            "Classify the overall tone of this passage from a company's 10-K filing "
            "as positive, negative, or neutral for the company. Answer with exactly "
            "one word: positive, negative, or neutral."
        ),
        "max_tokens": 10,
    },
}

RESULT_COLUMNS = ["firm", "question", "model", "temperature", "run", "output"]

# len(QUESTIONS) * len(TEMPERATURES) * N_RUNS = 1 * 2 * 200 = 400, matching the per-firm
# call count printed by the notebook's own Quick Config cell
# (`n_firms * len(TEMPERATURES) * N_RUNS`). Undefined in the shipped notebook -- see the
# commit that introduced this file for why defining it is the one deliberate behavior
# change in this lift, not a silent one.
TOTAL_PER_FIRM = len(QUESTIONS) * len(TEMPERATURES) * N_RUNS

SENTIMENT_MAP = {"positive": 1, "neutral": 0, "negative": -1}
SENTIMENT_ALIASES = {"neither": "neutral"}  # semantic near-misses ("neither positive
                                             # nor negative" -> neutral) -- a judgment
                                             # call, not a string-similarity match
RETURN_PERIOD = ("2025-01-01", "2026-01-01")  # calendar-2025 "synchronous" return

SIGNIFICANCE_LEVEL = 0.10  # two-sided. 0.10 -> 90% confidence. Change this one number.
COND_COLORS = {"default": "#005493", "0.0": "#d9730d"}   # dark blue (matches MS_submission/slides.tex
                                                          # sciblue) / orange -- separated by
                                                          # lightness, not just hue, so the pair
                                                          # survives grayscale and is colorblind-safe
GRIDLINE = "#e1e0d9"
TEXT_MUTED = "#898781"
TEXT_PRIMARY = "#0b0b0b"
SURFACE = "#fcfcfb"

csv_lock = threading.Lock()


def build_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com", max_retries=5)


def build_prompt(excerpt: str, question_key: str) -> str:
    instruction = QUESTIONS[question_key]["instruction"]
    return (
        "Below is an excerpt from a company's 10-K filing (Item 1 Business and "
        f"Item 1A Risk Factors).\n\n{excerpt}\n\n{instruction}"
    )


def load_firms() -> list:
    return sorted(p.stem for p in FILINGS_DIR.glob("*.txt"))


def cond_label(temperature) -> str:
    """Canonical string label for a temperature condition -- always a string (never a
    bare float/None) so the 'temperature' column and all lookups stay type-consistent
    whether read fresh or round-tripped through a CSV."""
    return "default" if temperature is None else str(temperature)


def firm_result_path(firm: str) -> Path:
    return RESULTS_DIR / f"{firm}.csv"


def load_matching_rows(path: Path) -> pd.DataFrame:
    """Read a results file and keep only rows saved under the CURRENT MODEL_LABEL.
    Rows from a different model do not count toward completion and must not survive
    into the final output. Returns an empty, correctly-columned frame if missing."""
    if not path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    df = pd.read_csv(path)
    return df[df["model"] == MODEL_LABEL].reset_index(drop=True)


def call_one(client, messages, temperature):
    """Returns (output_str, usage_or_None). Never raises -- API errors and a couple of
    finish_reason values worth retrying become an '__RETRY__ ...' string that is NOT
    saved, so the (condition, run) stays pending and gets retried on the next pass."""
    kwargs = dict(model=MODEL_ID, max_tokens=QUESTIONS["sentiment"]["max_tokens"],
                  extra_body=THINKING_DISABLED, messages=messages)
    if temperature is not None:
        kwargs["temperature"] = temperature
    try:
        r = client.chat.completions.create(**kwargs)
    except APIError as e:
        return f"__RETRY__ {type(e).__name__}: {e}", None
    choice = r.choices[0]
    if choice.finish_reason == "content_filter":
        return "REFUSED", r.usage
    if choice.finish_reason == "insufficient_system_resource":
        return "__RETRY__ insufficient_system_resource", None
    return (choice.message.content or "").strip(), r.usage


def save_row(tmp_path: Path, firm: str, temperature, run: int, output: str) -> None:
    row = {"firm": firm, "question": "sentiment", "model": MODEL_LABEL,
           "temperature": cond_label(temperature), "run": run, "output": output}
    with csv_lock:
        pd.DataFrame([row]).to_csv(tmp_path, mode="a", header=not tmp_path.exists(), index=False)


def process_firm(client, firm: str) -> None:
    excerpt = (FILINGS_DIR / f"{firm}.txt").read_text(encoding="utf-8")
    messages = [{"role": "user", "content": build_prompt(excerpt, "sentiment")}]
    tmp_path = RESULTS_DIR / f"{firm}.tmp.csv"
    final_path = firm_result_path(firm)

    # Reopen a "finished" file that doesn't fully match the current model (e.g. left
    # over from a MODEL_ID mix-up) instead of silently treating it as done.
    if final_path.exists():
        kept = load_matching_rows(final_path)
        if len(kept) == TOTAL_PER_FIRM:
            return  # genuinely complete under the current model, nothing to do
        os.remove(final_path)
        kept.to_csv(tmp_path, index=False)

    # Clean any tmp file down to rows from the current model only.
    if tmp_path.exists():
        before = pd.read_csv(tmp_path)
        kept = before[before["model"] == MODEL_LABEL].reset_index(drop=True)
        if len(kept) != len(before):
            print(f"  [{firm}] dropped {len(before) - len(kept)} row(s) saved under a "
                  f"different model, keeping {len(kept)} valid row(s) for {MODEL_LABEL}")
        kept.to_csv(tmp_path, index=False)
    else:
        kept = pd.DataFrame(columns=RESULT_COLUMNS)

    existing_lookup = {(str(r["temperature"]), int(r["run"])) for _, r in kept.iterrows()}
    pending = [(t, run) for t in TEMPERATURES for run in range(N_RUNS)
               if (cond_label(t), run) not in existing_lookup]
    if not pending:
        os.rename(tmp_path, final_path)
        return

    zero_temp_outputs = {r["output"] for _, r in kept.iterrows() if str(r["temperature"]) == "0.0"}

    # Warm the cache with ONE call, whichever condition happens to be first in the
    # pending list -- the prompt is identical across both conditions, so this single
    # write is shared by every remaining call below, for both conditions.
    first_temp, first_run = pending[0]
    output, _usage = call_one(client, messages, first_temp)
    if not output.startswith("__RETRY__"):
        save_row(tmp_path, firm, first_temp, first_run, output)
        pending = pending[1:]
        if cond_label(first_temp) == "0.0":
            zero_temp_outputs.add(output)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(call_one, client, messages, t): (t, run) for t, run in pending}
        for fut in as_completed(futures):
            t, run = futures[fut]
            output, _usage = fut.result()
            if output.startswith("__RETRY__"):
                continue  # not saved -- stays pending, retried on the next run of this cell
            save_row(tmp_path, firm, t, run, output)
            if cond_label(t) == "0.0":
                zero_temp_outputs.add(output)

    # Diagnostic, not a hard assertion -- API-based temp=0 is not guaranteed bit-exact
    # deterministic the way local MLX/PyTorch runs were.
    if len(zero_temp_outputs) > 1:
        print(f"  [{firm}] note: temperature=0.0 produced {len(zero_temp_outputs)} distinct "
              f"outputs across runs: {zero_temp_outputs}")

    final_df = load_matching_rows(tmp_path)
    if len(final_df) == TOTAL_PER_FIRM:
        final_df.to_csv(tmp_path, index=False)
        os.rename(tmp_path, final_path)
    else:
        print(f"  [{firm}] {len(final_df)}/{TOTAL_PER_FIRM} calls saved -- "
              "re-run this cell to retry the remainder")


def is_fully_done(firm: str) -> bool:
    path = firm_result_path(firm)
    if not path.exists():
        return False
    try:
        return len(load_matching_rows(path)) == TOTAL_PER_FIRM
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
          f"({TOTAL_PER_FIRM} rows/firm), {len(pending_firms)} remaining "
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
    print(df.groupby(["firm", "temperature"]).size().describe())
    combined_path = RESULTS_DIR.parent / f"{MODEL_ID.replace('.', '').replace('-', '_')}_sentiment_combined.csv"
    df.to_csv(combined_path, index=False)
    print(f"Saved combined file to {combined_path}")
    return df


def digitize_sentiment(output):
    key = str(output).strip().lower()
    if key in SENTIMENT_MAP:
        return SENTIMENT_MAP[key]
    if key in SENTIMENT_ALIASES:
        return SENTIMENT_MAP[SENTIMENT_ALIASES[key]]
    for word, val in SENTIMENT_MAP.items():   # keyword fallback for non-exact answers
        if word in key:
            return val
    # Fuzzy fallback for typos (e.g. "neural" for "neutral", 0.923 similarity via
    # difflib) -- a tight 0.8 cutoff catches near-misses without risking a false match
    # on a genuinely different word ("neither" is only 0.571 similar to "neutral" and
    # correctly does NOT match here; that's handled by SENTIMENT_ALIASES above instead).
    close = difflib.get_close_matches(key, SENTIMENT_MAP.keys(), n=1, cutoff=0.8)
    if close:
        return SENTIMENT_MAP[close[0]]
    return SENTIMENT_MAP["neutral"]  # every output gets a number, no N/A: anything that
                                      # isn't clearly positive or negative -- including a
                                      # genuinely unparseable answer or a content-filter
                                      # REFUSED -- is coded as neutral (0), never dropped


_UNSET = object()  # sentinel so the default re-reads module-level RESULTS_DIR at call
                    # time -- a literal default (e.g. save_dir=RESULTS_DIR) would bind
                    # to the object RESULTS_DIR pointed to at def time, not to whatever
                    # a caller later reassigns ds.RESULTS_DIR to (e.g. --results-dir)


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
    df["temperature"] = df["temperature"].astype(str)
    df["tone"] = df["output"].map(digitize_sentiment)
    assert df["tone"].notna().all(), (
        "digitize_sentiment returned None somewhere -- this should be impossible now that "
        "the unparseable case defaults to neutral instead. Check the function above."
    )
    print(f"{len(df)} rows, all assigned a numeric tone (no N/A by design)")

    firms_in_data = sorted(df["firm"].unique())
    print(f"\nFetching {RETURN_PERIOD[0]} to {RETURN_PERIOD[1]} returns for {len(firms_in_data)} firms...")
    returns = fetch_returns(firms_in_data)
    print(f"\n{len(returns)}/{len(firms_in_data)} firms have return data")
    return df, returns


def regress_one(df: pd.DataFrame, returns: pd.Series, temperature, run: int):
    cond = cond_label(temperature)
    sub = df[(df["temperature"] == cond) & (df["run"] == run)][["firm", "tone"]].dropna()
    merged = sub.set_index("firm").join(returns, how="inner").dropna()
    if len(merged) < 3:
        return None
    X = sm.add_constant(merged["tone"])
    fit = sm.OLS(merged["return"], X).fit()
    return {"temperature": cond, "run": run, "coef": fit.params["tone"], "se": fit.bse["tone"],
            "t": fit.tvalues["tone"], "p": fit.pvalues["tone"], "n": int(fit.nobs)}


def run_regressions(df: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    reg_rows = [regress_one(df, returns, t, run) for t in TEMPERATURES for run in range(N_RUNS)]
    reg_df = pd.DataFrame([r for r in reg_rows if r is not None])
    print(f"{len(reg_df)}/{len(TEMPERATURES) * N_RUNS} (condition, run) pairs produced a valid "
          "regression (>= 3 firms with both tone and return)")

    reg_path = RESULTS_DIR.parent / f"{MODEL_ID.replace('.', '').replace('-', '_')}_sentiment_regressions.csv"
    reg_df.to_csv(reg_path, index=False)
    print(f"Saved {len(reg_df)} regression results to {reg_path}\n")
    print(reg_df.groupby("temperature")[["coef", "t", "p"]].describe())
    return reg_df


def plot_tstat_distribution(reg_df: pd.DataFrame):
    import matplotlib.pyplot as plt
    from scipy import stats as scipy_stats

    t_crit = scipy_stats.norm.ppf(1 - SIGNIFICANCE_LEVEL / 2)

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    for temperature in TEMPERATURES:
        cond = cond_label(temperature)
        t_values = reg_df.loc[reg_df["temperature"] == cond, "t"].dropna().values
        if len(t_values) == 0:
            continue
        color = COND_COLORS.get(cond, TEXT_MUTED)
        cond_display = "no temperature specified" if cond == "default" else f"temperature={cond}"
        ax.hist(t_values, bins=min(20, max(5, len(t_values) // 2)), color=color, alpha=0.35,
                edgecolor=SURFACE, linewidth=1, density=True,
                label=f"{cond_display} ({len(t_values)} runs)")
        if len(t_values) >= 5:
            kde = scipy_stats.gaussian_kde(t_values)
            xs = np.linspace(t_values.min() - 1, t_values.max() + 1, 300)
            ax.plot(xs, kde(xs), color=color, linewidth=2)

    for crit in (-t_crit, t_crit):
        ax.axvline(crit, color=TEXT_MUTED, linewidth=1, linestyle="--")
    ax.axvline(0, color=TEXT_MUTED, linewidth=1)

    ax.set_xlabel("t-statistic (tone coefficient)", color=TEXT_PRIMARY)
    ax.set_ylabel("density", color=TEXT_PRIMARY)
    ax.set_title(f"{MODEL_LABEL}: distribution of t-statistics, both conditions\n"
                 f"({RETURN_PERIOD[0]} to {RETURN_PERIOD[1]} return ~ digitized sentiment)",
                 color=TEXT_PRIMARY, fontsize=11)
    ax.grid(axis="y", color=GRIDLINE, linewidth=1)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRIDLINE)

    legend = ax.legend(loc="upper right", frameon=True, facecolor="white",
                        edgecolor=GRIDLINE, framealpha=1.0, fontsize=9)
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)

    sig_lines = []
    for temperature in TEMPERATURES:
        cond = cond_label(temperature)
        t_values = reg_df.loc[reg_df["temperature"] == cond, "t"].dropna().values
        if len(t_values):
            pct_sig = (np.abs(t_values) > t_crit).mean()
            cond_display = "default" if cond == "default" else f"temp={cond}"
            sig_lines.append(f"{cond_display}: {pct_sig:.0%}")
    ax.text(0.02, 0.96, f"significant at |t|>{t_crit:.3f} ({SIGNIFICANCE_LEVEL:.0%} two-sided): "
            + ", ".join(sig_lines),
            transform=ax.transAxes, color=TEXT_MUTED, fontsize=9, va="top",
            bbox=dict(facecolor="white", edgecolor=GRIDLINE, boxstyle="round,pad=0.4", alpha=1.0))

    plt.tight_layout()
    fig_path = RESULTS_DIR.parent / f"{MODEL_ID.replace('.', '').replace('-', '_')}_tstat_distribution.png"
    plt.savefig(fig_path, dpi=150, facecolor=fig.get_facecolor())
    plt.savefig(fig_path.with_suffix(".pdf"), facecolor=fig.get_facecolor())
    print(f"Saved figure to {fig_path}")
    return fig, fig_path
