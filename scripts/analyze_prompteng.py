#!/usr/bin/env python3
"""Analysis for the Gemma prompt-engineering experiment.

Reads results_gemma_prompteng/ (per-firm raw outputs + logit_margins.csv) and
produces, per (prompt_id, temperature):

  - label distribution and parse-route breakdown (exact / alias / substring /
    fuzzy / default). "parse-fail rate" = share NOT resolved by exact match --
    the quantity P1's rigid output contract is meant to drive down.
  - label churn: K (firms that ever disagree with their own majority across
    runs), k (firms a typical single run disagrees on), mean pairwise run
    agreement. Adapted from scripts/label_instability.py.
  - downstream t-statistic: one OLS of 2025 return on digitized tone per run,
    then the distribution's mean / sd / range / % significant, plus the count
    of runs that produced NO regression (and why).

Plus a scatter of per-firm label churn against the sentiment-token logit margin
(paper Section 3: a sharper prompt widens the margin, which is what suppresses
churn).

Returns are read from data/crosscheck/returns_2025.csv -- the same cached series
the repo's other cross-checks use, so a t-stat difference between prompts is
attributable to model output, not to returns pulled on a different day. If the
file is absent it is fetched once and written there.

Usage:
    python scripts/analyze_prompteng.py
"""
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as scipy_stats

from llm_randomness.providers import gemma_prompteng as gpe

ROOT = Path(__file__).resolve().parent.parent
# Read-only seed: the shared series every other cross-check in the repo uses. We
# never write back to it (a rewrite would churn float round-off into a file other
# scripts diff against); EA and any other gaps are filled into our own copy below.
SHARED_RETURNS_CSV = ROOT / "data" / "crosscheck" / "returns_2025.csv"
OUT_DIR = ROOT / "data" / "prompteng"
RETURNS_CSV = OUT_DIR / "returns_2025.csv"
N_PAIR_SAMPLES = 2000
RNG_SEED = 0


# --------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------

def load_all(results_dir: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(results_dir.glob("*.csv")):
        if p.name == "logit_margins.csv":
            continue
        f = gpe.load_matching_rows(p)
        if len(f):
            frames.append(f)
    if not frames:
        raise SystemExit(f"no in-scope rows under {results_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["temperature"] = df["temperature"].astype(float)
    df["run"] = df["run"].astype(int)
    parsed = df["output"].map(gpe.classify_parse)
    df["tone"] = parsed.map(lambda x: x[0])
    df["route"] = parsed.map(lambda x: x[1])
    df["label"] = df["output"].astype(str).str.strip().str.lower()
    return df


def complete_firms(df: pd.DataFrame) -> list:
    """firms whose row count matches TOTAL_PER_FIRM for EVERY prompt -- the only
    firms safe to compare across prompts (load_firms() is size-sorted, so an
    interrupted run leaves early prompts with more firms than late ones)."""
    per = df.groupby(["firm", "prompt_id"]).size().unstack(fill_value=0)
    want_per_prompt = len(gpe.QUESTIONS) * sum(gpe.RUNS_PER_TEMP.values())
    ok = (per == want_per_prompt).all(axis=1)
    return sorted(per.index[ok])


def get_returns(tickers) -> pd.Series:
    seed = RETURNS_CSV if RETURNS_CSV.exists() else SHARED_RETURNS_CSV
    if seed.exists():
        s = pd.read_csv(seed, index_col=0).iloc[:, 0]
        missing = [t for t in tickers if t not in s.index]
        if missing:
            print(f"  {len(missing)} tickers absent from cache, fetching: {missing}")
            extra = gpe.fetch_returns(missing)
            if len(extra):
                s = pd.concat([s, extra])
    else:
        print("  no cached returns, fetching all (one time)")
        RETURNS_CSV.parent.mkdir(parents=True, exist_ok=True)
        s = gpe.fetch_returns(list(tickers))
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.index = s.index.astype(str)
    s.name = "return"
    s.to_csv(RETURNS_CSV)
    return s


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def churn(sub: pd.DataFrame, rng) -> dict:
    """sub: rows for one (prompt_id, temperature). Uses raw labels, not digitized
    tone (digitize collapses unparseable -> neutral, erasing real churn)."""
    n_firms = sub["firm"].nunique()
    per_firm = sub.groupby("firm")["label"]
    K = int((per_firm.nunique() > 1).sum())

    modal = per_firm.agg(lambda s: s.value_counts().idxmax())
    ks = []
    for _, run_df in sub.groupby("run"):
        rl = run_df.set_index("firm")["label"]
        ks.append(int((rl != modal.reindex(rl.index)).sum()))
    k = float(np.mean(ks)) if ks else float("nan")

    wide = sub.pivot_table(index="firm", columns="run", values="label",
                           aggfunc="first")
    runs = wide.columns.to_numpy()
    if len(runs) < 2:
        agree = float("nan")
    else:
        n_pairs = min(N_PAIR_SAMPLES, len(runs) * (len(runs) - 1) // 2)
        seen, vals = set(), []
        pool = list(combinations(runs, 2))
        rng.shuffle(pool)
        for a, b in pool[:n_pairs]:
            vals.append((wide[a] == wide[b]).mean())
        agree = float(np.mean(vals)) if vals else float("nan")

    return {"n_firms": n_firms, "K_ever_disagree": K,
            "pct_ever_disagree": round(K / n_firms * 100, 1),
            "k_typical_run": round(k, 2),
            "mean_pairwise_agreement_pct": round(agree * 100, 1)}


def per_firm_churn(sub: pd.DataFrame) -> pd.Series:
    """firm -> fraction of runs whose label != that firm's majority label."""
    modal = sub.groupby("firm")["label"].agg(lambda s: s.value_counts().idxmax())
    n_runs = sub["run"].nunique()
    off = sub["label"].to_numpy() != sub["firm"].map(modal).to_numpy()
    s = pd.Series(off, index=sub["firm"].to_numpy()).groupby(level=0).sum() / n_runs
    return s.rename_axis("firm")


def regress_runs(sub: pd.DataFrame, returns: pd.Series) -> tuple:
    """one OLS per run. Returns (t_values, skip_reasons dict)."""
    ts, skips = [], {"lt3_firms": 0, "zero_variance_tone": 0}
    for run, g in sub.groupby("run"):
        m = g.set_index("firm")[["tone"]].join(returns, how="inner").dropna()
        m["tone"] = m["tone"].astype(float)
        m["return"] = m["return"].astype(float)
        if len(m) < 3:
            skips["lt3_firms"] += 1
            continue
        if m["tone"].nunique() < 2:
            skips["zero_variance_tone"] += 1
            continue
        fit = sm.OLS(m["return"], sm.add_constant(m["tone"])).fit()
        ts.append(float(fit.tvalues["tone"]))
    return np.array(ts), skips


# --------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------

def plot_tstats(summary_ts: dict, out_dir: Path):
    import matplotlib.pyplot as plt

    t_crit = scipy_stats.norm.ppf(1 - gpe.SIGNIFICANCE_LEVEL / 2)
    prompts = list(gpe.PROMPTS)
    temps = gpe.TEMPERATURES
    fig, axes = plt.subplots(len(temps), len(prompts),
                             figsize=(4 * len(prompts), 3.2 * len(temps)),
                             squeeze=False)
    for i, temp in enumerate(temps):
        for j, pid in enumerate(prompts):
            ax = axes[i][j]
            t = summary_ts.get((pid, temp), np.array([]))
            if len(t) > 1 and t.std() > 1e-9:
                ax.hist(t, bins=min(25, max(5, len(t) // 4)),
                        color="#2a78d6", alpha=0.55, edgecolor="white")
            elif len(t):
                ax.axvline(t[0], color="#2a78d6", lw=3)
            for c in (-t_crit, t_crit):
                ax.axvline(c, color="#898781", ls="--", lw=1)
            ax.set_title(f"{pid}, T={temp}  (n={len(t)})", fontsize=9)
            ax.tick_params(labelsize=8)
    fig.suptitle("t-statistic of tone coefficient across runs, by prompt")
    fig.supxlabel("t-statistic")
    fig.tight_layout()
    path = out_dir / "tstat_grid.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=140)
    print(f"  saved {path} (+ .png)")


def plot_margin_vs_churn(pf: pd.DataFrame, out_dir: Path):
    import matplotlib.pyplot as plt

    if pf.empty:
        print("  margin-vs-churn: no overlapping data, skipped")
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for pid, g in pf.groupby("prompt_id"):
        ax.scatter(g["margin_logprob"], g["firm_churn"], s=18, alpha=0.6, label=pid)
    ax.set_xlabel("sentiment-token logit margin (log-prob, top1 - top2)")
    ax.set_ylabel("per-firm label churn at T=1.5 (fraction of runs off majority)")
    ax.set_title("Sharper prompt -> wider margin -> less churn")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "margin_vs_churn.pdf"
    fig.savefig(path)
    print(f"  saved {path}")


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def run(results_dir: Path = None):
    results_dir = Path(results_dir) if results_dir else gpe.RESULTS_DIR
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    df = load_all(results_dir)
    firms = complete_firms(df)
    print(f"{df['firm'].nunique()} firms present; "
          f"{len(firms)} complete across all {len(gpe.PROMPTS)} prompts -- "
          "analysis restricted to those")
    if not firms:
        print("nothing complete across all prompts yet; run more generation")
        return
    df = df[df["firm"].isin(firms)]

    returns = get_returns(firms)
    print(f"{returns.reindex(firms).notna().sum()}/{len(firms)} firms have returns\n")

    logit = pd.DataFrame()
    if gpe.LOGIT_CSV.exists():
        logit = pd.read_csv(gpe.LOGIT_CSV)
        logit = logit[logit["firm"].isin(firms)]

    rows, ts_store, pf_rows = [], {}, []
    for pid in gpe.PROMPTS:
        for temp in gpe.TEMPERATURES:
            sub = df[(df["prompt_id"] == pid) & (df["temperature"] == temp)]
            if sub.empty:
                continue
            route_counts = sub["route"].value_counts().to_dict()
            n = len(sub)
            label_dist = sub["label"].map(
                lambda x: x if x in gpe.SENTIMENT_MAP else "other"
            ).value_counts().to_dict()
            ch = churn(sub, rng)
            t_values, skips = regress_runs(sub, returns)
            ts_store[(pid, temp)] = t_values
            t_crit = scipy_stats.norm.ppf(1 - gpe.SIGNIFICANCE_LEVEL / 2)
            rows.append({
                "prompt_id": pid, "temperature": temp,
                **ch,
                "parse_fail_pct": round(100 * (1 - route_counts.get("exact", 0) / n), 1),
                "route_substring": route_counts.get("substring", 0),
                "route_fuzzy": route_counts.get("fuzzy", 0),
                "route_default": route_counts.get("default", 0),
                "label_positive": label_dist.get("positive", 0),
                "label_neutral": label_dist.get("neutral", 0),
                "label_negative": label_dist.get("negative", 0),
                "label_other": label_dist.get("other", 0),
                "n_regressions": len(t_values),
                "reg_skip_lt3": skips["lt3_firms"],
                "reg_skip_zerovar": skips["zero_variance_tone"],
                "t_mean": round(float(np.mean(t_values)), 3) if len(t_values) else np.nan,
                "t_sd": round(float(np.std(t_values)), 3) if len(t_values) else np.nan,
                "t_min": round(float(np.min(t_values)), 3) if len(t_values) else np.nan,
                "t_max": round(float(np.max(t_values)), 3) if len(t_values) else np.nan,
                "pct_significant": round(float(np.mean(np.abs(t_values) > t_crit) * 100), 1)
                if len(t_values) else np.nan,
            })

            if temp == 1.5:
                pfc = per_firm_churn(sub).rename("firm_churn").reset_index()
                pfc["prompt_id"] = pid
                pf_rows.append(pfc)

    summary = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print(summary.to_string(index=False))
    summary_path = OUT_DIR / "summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nsaved {summary_path}")

    pf = pd.DataFrame()
    if pf_rows and not logit.empty:
        pf = pd.concat(pf_rows, ignore_index=True).merge(
            logit[["firm", "prompt_id", "margin_logprob", "margin_prob",
                   "argmax_is_sentiment"]],
            on=["firm", "prompt_id"], how="left")
        pf.to_csv(OUT_DIR / "per_firm_margin_churn.csv", index=False)

    plot_tstats(ts_store, OUT_DIR)
    plot_margin_vs_churn(pf, OUT_DIR)

    if not logit.empty:
        agg = logit.groupby("prompt_id").agg(
            mean_margin_logprob=("margin_logprob", "mean"),
            median_margin_logprob=("margin_logprob", "median"),
            mean_p_argmax=("p_argmax", "mean"),
            pct_argmax_sentiment=("argmax_is_sentiment", "mean"),
        )
        agg["pct_argmax_sentiment"] *= 100
        print("\nlogit margin by prompt (once per firm, temperature-independent):")
        print(agg.round(3).to_string())
        agg.to_csv(OUT_DIR / "logit_margin_by_prompt.csv")


if __name__ == "__main__":
    run()
