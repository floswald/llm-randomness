"""Sentiment protocol -- Gemma, run locally via MLX, two temperature conditions.

Lifted near-verbatim from notebooks/run_protocol_gemma.ipynb. Reproduces
Figure 3 (right) of the paper.

Notebook-cell globals become explicit function parameters where the notebook
relied on execution-order state instead -- otherwise this is the same code
as shipped. Three things genuinely differ from deepseek.py/openai_gpt.py,
preserved as-is rather than unified:
  - load_firms() sorts by file size (smallest/cheapest first), not alphabetically.
  - load_matching_rows() filters by (question, temperature, run) IN SCOPE, not by
    model label -- and the 'temperature' column round-trips as float, not string.
  - regress_one_run() additionally skips zero-variance tone (all runs agreeing),
    and temperature=0.0 disagreement RAISES (aborts the firm) rather than warning.

One deliberate fix: combine_results() used to glob both "*.csv" and "*.tmp.csv"
and double-count every in-progress firm's rows, since "*.csv" already matches
"*.tmp.csv". Fixed to a single glob -- INCLUSION of in-progress rows is kept
(that part is intentional, per this notebook's own "Combine" markdown cell),
only the duplication was a bug. See _finished_csv_files() in deepseek.py /
openai_gpt.py for the opposite fix: those two exclude tmp rows entirely,
since their own combine cell assumes only finished firms are counted.

CachedGemmaSession (imported from .gemma_cache) is the original file the
notebook's "gemma_cache.py beside the notebook" refers to -- not present in this
repo's git history, supplied directly and verified live: ~42s one-time prefill,
then ~0.2s/generate() call against the real pinned weights. See gemma_cache.py's
own docstring for its snapshot-and-reconstruct design and why the generic
prefix-cache path a first-pass reconstruction used here doesn't work for
Gemma-4's mixed KVCache/RotatingKVCache layers.
"""
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
import difflib

ROOT = Path.cwd()
CORPUS_DIR = ROOT / "item1_and_item1a_excerpts"   # <-- annual-report excerpts shipped with this package
RESULTS_DIR = ROOT / "results_gemma"              # <-- where output CSVs go
DATA_DIR = ROOT / "data"                          # <-- combined CSV, regression table, figures

MODEL_LABEL = "gemma"
GEMMA_REPO = "unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit"
GEMMA_REVISION = "6b06e97d84a334c3ec934d61d4f5c80fb2b889d6"   # pinned for reproducibility

N_RUNS = 200       # repeated calls per firm PER TEMPERATURE
TEMPERATURES = [0.0, 1.5]   # the two conditions: greedy decoding vs high-temperature sampling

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
TOTAL_PER_FIRM = len(QUESTIONS) * len(TEMPERATURES) * N_RUNS

SENTIMENT_MAP = {"positive": 1, "neutral": 0, "negative": -1}
SENTIMENT_ALIASES = {"neither": "neutral"}
RETURN_PERIOD = ("2025-01-01", "2026-01-01")  # calendar-2025 "synchronous" return

SIGNIFICANCE_LEVEL = 0.10  # two-sided. 0.10 -> 90% confidence. Change this one number.
T_COLOR = "#2a78d6"       # categorical slot 1 (blue), single series per plot
GRIDLINE = "#e1e0d9"
TEXT_MUTED = "#898781"
TEXT_PRIMARY = "#0b0b0b"
SURFACE = "#fcfcfb"


def build_prompt(excerpt: str, question_key: str) -> str:
    instruction = QUESTIONS[question_key]["instruction"]
    return (
        "Below is an excerpt from a company's 10-K filing (Item 1 Business and "
        f"Item 1A Risk Factors).\n\n{excerpt}\n\n{instruction}"
    )


def load_firms() -> list:
    """Every firm with an excerpt, smallest file first -- file size is a good proxy for
    token count, so the cheapest firms are processed first."""
    return sorted((p.stem for p in CORPUS_DIR.glob("*.txt")),
                  key=lambda t: (CORPUS_DIR / f"{t}.txt").stat().st_size)


def load_matching_rows(path: Path) -> pd.DataFrame:
    """Rows from `path` that fall within the CURRENT scope (question in QUESTIONS,
    temperature in TEMPERATURES, run < N_RUNS). Older out-of-scope rows (e.g.
    risk_topic/summary now that QUESTIONS has shrunk to just sentiment) are
    preserved on disk but excluded here -- never deleted, just not counted."""
    if not path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    df = pd.read_csv(path)
    mask = (
        df["question"].isin(QUESTIONS.keys())
        & df["temperature"].isin(TEMPERATURES)
        & (df["run"] < N_RUNS)
    )
    return df[mask].reset_index(drop=True)


def process_firm(firm: str, make_session) -> None:
    """make_session(prompt) -> CachedGemmaSession, one prefill reused for every
    (temperature, run) call on that (firm, question) prompt."""
    excerpt = (CORPUS_DIR / f"{firm}.txt").read_text(encoding="utf-8")
    tmp_path = RESULTS_DIR / f"{firm}.tmp.csv"
    final_path = RESULTS_DIR / f"{firm}.csv"

    if final_path.exists():
        if len(load_matching_rows(final_path)) == TOTAL_PER_FIRM:
            return  # already fully covers the current scope
        if tmp_path.exists():
            raise RuntimeError(
                f"{firm}: both {final_path.name} and {tmp_path.name} exist -- "
                "inconsistent state, resolve manually before re-running"
            )
        os.rename(final_path, tmp_path)

    existing_lookup = {}
    for _, r in load_matching_rows(tmp_path).iterrows():
        existing_lookup[(r["question"], float(r["temperature"]), int(r["run"]))] = r["output"]

    try:
        t0 = time.time()
        for qkey, qspec in QUESTIONS.items():
            pending_keys = [
                (qkey, temp, run) for temp in TEMPERATURES for run in range(N_RUNS)
                if (qkey, temp, run) not in existing_lookup
            ]
            session = make_session(build_prompt(excerpt, qkey)) if pending_keys else None
            for temp in TEMPERATURES:
                temp_outputs = []
                for run in range(N_RUNS):
                    key = (qkey, temp, run)
                    if key in existing_lookup:
                        output = existing_lookup[key]
                    else:
                        output = session.generate(qspec["max_tokens"], temp)
                        row = {"firm": firm, "question": qkey, "model": MODEL_LABEL,
                               "temperature": temp, "run": run, "output": output}
                        pd.DataFrame([row]).to_csv(
                            tmp_path, mode="a", header=not tmp_path.exists(), index=False
                        )
                    temp_outputs.append(output)
                if temp == 0.0 and len(set(temp_outputs)) != 1:
                    raise RuntimeError(
                        f"DETERMINISM VIOLATION: {firm}/{qkey} temp=0.0 produced "
                        f"{len(set(temp_outputs))} distinct outputs across {N_RUNS} "
                        f"runs: {set(temp_outputs)}"
                    )
            del session
        os.rename(tmp_path, final_path)
        print(f"[{MODEL_LABEL}] {firm} done in {time.time()-t0:.0f}s")
    except Exception as e:
        print(f"[{MODEL_LABEL}] [FAILED] {firm}: {type(e).__name__}: {e}")
        traceback.print_exc()
        # partial tmp_path (if any) stays -- resumes from here next run


def run_all() -> None:
    """Load Gemma once (if any firm is pending), then process every not-yet-complete
    firm. Requires mlx + mlx_vlm + huggingface_hub -- Apple Silicon only."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    from .gemma_cache import CachedGemmaSession

    firms = load_firms()
    pending = [f for f in firms if not (
        (RESULTS_DIR / f"{f}.csv").exists()
        and len(load_matching_rows(RESULTS_DIR / f"{f}.csv")) == TOTAL_PER_FIRM
    )]
    print(f"[{MODEL_LABEL}] {len(firms) - len(pending)}/{len(firms)} firms already "
          f"complete under the current scope, {len(pending)} remaining\n")

    if pending:
        import mlx.core as mx
        from huggingface_hub import snapshot_download
        from mlx_vlm import load

        mx.random.seed(0)
        local_path = snapshot_download(GEMMA_REPO, revision=GEMMA_REVISION)
        model, processor = load(local_path)
        print(f"Gemma loaded ({GEMMA_REPO} @ {GEMMA_REVISION[:12]})\n")

        def make_session(prompt: str) -> "CachedGemmaSession":
            return CachedGemmaSession(model, processor, prompt)

        t_start = time.time()
        for firm in pending:
            process_firm(firm, make_session)
        print(f"\nDone this session in {(time.time()-t_start)/60:.1f}min")

        del model, processor
        import gc
        gc.collect()


def combine_results():
    # By design (see the notebook's own "Combine" cell), this includes in-progress
    # rows -- glob("*.csv") already matches "*.tmp.csv" (it ends in ".csv"), so the
    # separate "*.tmp.csv" glob that used to sit here just double-counted every tmp
    # file's rows. Fixed to the single glob; inclusion of tmp rows is preserved.
    csv_files = sorted(RESULTS_DIR.glob("*.csv"))
    frames = [f for f in (load_matching_rows(p) for p in csv_files) if len(f)]

    if not frames:
        print("No in-scope rows yet.")
        return None
    df = pd.concat(frames, ignore_index=True)
    print(f"{len(df)} in-scope rows from {df['firm'].nunique()} firm(s)")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    combined_path = DATA_DIR / "gemma_200runs_2temps_combined.csv"
    df.to_csv(combined_path, index=False)
    print(f"Saved combined file to {combined_path}")
    return df


def digitize_sentiment(output) -> int:
    key = str(output).strip().lower()
    if key in SENTIMENT_MAP:
        return SENTIMENT_MAP[key]
    if key in SENTIMENT_ALIASES:
        return SENTIMENT_MAP[SENTIMENT_ALIASES[key]]
    for word, val in SENTIMENT_MAP.items():
        if word in key:
            return val
    close = difflib.get_close_matches(key, SENTIMENT_MAP.keys(), n=1, cutoff=0.8)
    if close:
        return SENTIMENT_MAP[close[0]]
    return SENTIMENT_MAP["neutral"]  # every output gets a number, no N/A


_UNSET = object()  # sentinel so the default re-reads module-level RESULTS_DIR at call
                    # time -- a literal default (e.g. save_dir=RESULTS_DIR) would bind
                    # to the object RESULTS_DIR pointed to at def time, not to whatever
                    # a caller later reassigns gm.RESULTS_DIR to (e.g. --results-dir)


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
    """Load every firm's in-scope results, digitize sentiment, and fetch matching
    returns. Returns (sent_df, returns)."""
    sent_df = pd.concat([load_matching_rows(p) for p in sorted(RESULTS_DIR.glob("*.csv"))],
                         ignore_index=True)
    sent_df["tone"] = sent_df["output"].map(digitize_sentiment)
    assert sent_df["tone"].notna().all(), "every output must map to a number -- see digitize_sentiment"
    print(f"{len(sent_df)} rows, all assigned a numeric tone (no N/A by design)")
    print(sent_df["tone"].value_counts())

    firms_in_data = sorted(sent_df["firm"].unique())
    print(f"\nFetching {RETURN_PERIOD[0]} to {RETURN_PERIOD[1]} returns for {len(firms_in_data)} firms...")
    returns = fetch_returns(firms_in_data)
    print(f"\n{len(returns)}/{len(firms_in_data)} firms have return data")
    return sent_df, returns


def regress_one_run(sent_df: pd.DataFrame, returns: pd.Series, temperature: float, run: int):
    sub = sent_df[(sent_df["temperature"] == temperature) & (sent_df["run"] == run)][["firm", "tone"]]
    merged = sub.set_index("firm").join(returns, how="inner").dropna()
    if len(merged) < 3 or merged["tone"].nunique() < 2:
        return None
    X = sm.add_constant(merged["tone"])
    fit = sm.OLS(merged["return"], X).fit()
    return {"temperature": temperature, "run": run, "coef": fit.params["tone"],
            "se": fit.bse["tone"], "t": fit.tvalues["tone"], "p": fit.pvalues["tone"],
            "n": int(fit.nobs)}


def run_regressions(sent_df: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    results = []
    skipped = 0
    for temperature in TEMPERATURES:
        for run in range(N_RUNS):
            r = regress_one_run(sent_df, returns, temperature, run)
            (results.append(r) if r is not None else None)
            skipped += r is None
    reg_df = pd.DataFrame(results)
    print(f"{len(reg_df)}/{len(TEMPERATURES) * N_RUNS} (temperature, run) pairs produced a valid regression "
          f"({skipped} skipped: <3 firms or zero-variance tone)")
    print(reg_df.groupby("temperature").size())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    reg_path = DATA_DIR / "gemma_sentiment_regressions.csv"
    reg_df.to_csv(reg_path, index=False)
    print(f"\nSaved {len(reg_df)} regression results to {reg_path}\n")
    print(reg_df.groupby("temperature")[["coef", "t", "p", "n"]].describe())
    return reg_df


def plot_tstat_distributions(reg_df: pd.DataFrame):
    """One figure per temperature (not overlaid, unlike deepseek/openai_gpt) --
    temperature=0.0 collapses to a single deterministic point, drawn as a vertical
    line rather than a histogram. Returns a list of (temperature, fig, fig_path)."""
    import matplotlib.pyplot as plt
    from scipy import stats as scipy_stats

    t_crit = scipy_stats.norm.ppf(1 - SIGNIFICANCE_LEVEL / 2)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = []

    for temperature in TEMPERATURES:
        t_values = reg_df.loc[reg_df["temperature"] == temperature, "t"].dropna().values

        fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
        ax.set_facecolor(SURFACE)

        if len(t_values) > 1 and t_values.std() > 1e-8:
            n_bins = min(20, max(5, len(t_values) // 2))
            ax.hist(t_values, bins=n_bins, color=T_COLOR, alpha=0.35, edgecolor=SURFACE,
                    linewidth=2, density=True)
            if len(t_values) >= 5:
                kde = scipy_stats.gaussian_kde(t_values)
                xs = np.linspace(t_values.min() - 1, t_values.max() + 1, 300)
                ax.plot(xs, kde(xs), color=T_COLOR, linewidth=2)
        elif len(t_values):
            # temperature=0.0: every run is identical (deterministic), so all
            # t-values collapse to one point -- a vertical line, not a histogram.
            ax.axvline(t_values[0], color=T_COLOR, linewidth=3)
            ax.text(t_values[0], 0.5, f"  t = {t_values[0]:.3f}\n  (deterministic -- every run identical)",
                    transform=ax.get_xaxis_transform(), color=T_COLOR, fontsize=9, va="center")

        for crit in (-t_crit, t_crit):
            ax.axvline(crit, color=TEXT_MUTED, linewidth=1, linestyle="--")
        ax.axvline(0, color=TEXT_MUTED, linewidth=1)

        ax.set_xlabel("t-statistic (tone coefficient)", color=TEXT_PRIMARY)
        ax.set_ylabel("density", color=TEXT_PRIMARY)
        ax.set_title(f"Gemma-4 (temperature={temperature}): distribution of t-statistics across {len(t_values)} runs\n"
                     f"({RETURN_PERIOD[0]} to {RETURN_PERIOD[1]} return ~ digitized sentiment)",
                     color=TEXT_PRIMARY, fontsize=11)
        ax.grid(axis="y", color=GRIDLINE, linewidth=1)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(GRIDLINE)

        if len(t_values):
            pct_sig = (np.abs(t_values) > t_crit).mean()
            ax.text(0.02, 0.96, f"significant at |t|>{t_crit:.3f} ({SIGNIFICANCE_LEVEL:.0%} two-sided) "
                    f"in {pct_sig:.0%} of runs",
                    transform=ax.transAxes, color=TEXT_MUTED, fontsize=9, va="top",
                    bbox=dict(boxstyle="round", facecolor="white", edgecolor=GRIDLINE))

        plt.tight_layout()
        temp_label = str(temperature).replace(".", "")
        fig_path = DATA_DIR / f"gemma_tstat_distribution_temp{temp_label}.pdf"
        plt.savefig(fig_path, facecolor=fig.get_facecolor())
        print(f"Saved figure to {fig_path}")
        out.append((temperature, fig, fig_path))

    return out
