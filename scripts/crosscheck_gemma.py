#!/usr/bin/env python3
"""Cross-check results_gemma (freshly generated, LOCAL AND PARTIAL) against the
canonical protocol data behind the paper's Gemma_4_tstat_distribution.pdf (see
protocol_data.py -- shared Google Drive folder, not the local protocol_* dirs).

CAVEAT: results_gemma is an incomplete run (as of writing, far fewer than 100 firms).
Its regressions use whatever firms are present -- a much smaller cross-section than
protocol's 100 firms, so noisier t-stats are expected from sample size alone, on top
of any genuine LLM output drift. Do not read a t-stat/significance gap here as
drift until the local run is complete and the firm counts match.

Reuses the returns cache from crosscheck_deepseek.py if present (same firm universe,
same RETURN_PERIOD) instead of re-fetching.

Usage:
    python scripts/crosscheck_gemma.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from llm_randomness.providers import gemma as gm
from protocol_data import PROTOCOL_GEMMA_DIR

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "crosscheck"
RETURNS_CACHE = OUT_DIR / "returns_2025.csv"

SOURCES = {
    "results": ROOT / "results_gemma",
    "protocol": PROTOCOL_GEMMA_DIR,
}


def load_source(results_dir: Path) -> pd.DataFrame:
    csv_files = sorted(p for p in results_dir.glob("*.csv") if not p.name.endswith(".tmp.csv"))
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df["tone"] = df["output"].map(gm.digitize_sentiment)
    return df


def get_returns(firms: list) -> pd.Series:
    if RETURNS_CACHE.exists():
        cached = pd.read_csv(RETURNS_CACHE, index_col=0)["return"]
        missing = [f for f in firms if f not in cached.index]
        if not missing:
            print(f"Using cached returns from {RETURNS_CACHE}")
            return cached
        print(f"Cache missing {missing}, fetching fresh...")
    print("Fetching returns...")
    returns = gm.fetch_returns(sorted(set(firms)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    returns.to_frame(name="return").to_csv(RETURNS_CACHE)
    return returns


def run_regressions(df: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    rows = [gm.regress_one_run(df, returns, t, run) for t in gm.TEMPERATURES for run in range(gm.N_RUNS)]
    return pd.DataFrame([r for r in rows if r is not None])


def summarize(reg_df: pd.DataFrame, t_crit: float) -> pd.DataFrame:
    out = []
    for temp, sub in reg_df.groupby("temperature"):
        t = sub["t"].values
        out.append({
            "temperature": temp, "n_regressions": len(t), "t_mean": t.mean(), "t_std": t.std(),
            "pct_significant": (np.abs(t) > t_crit).mean(), "pct_positive_sign": (t > 0).mean(),
        })
    return pd.DataFrame(out)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dfs = {name: load_source(path) for name, path in SOURCES.items()}
    for name, df in dfs.items():
        n_firms = df["firm"].nunique()
        print(f"{name}: {n_firms} firm(s)" + (" -- PARTIAL RUN, interpret with caution" if n_firms < 100 else ""))

    all_firms = sorted(set().union(*[set(df["firm"]) for df in dfs.values()]))
    returns = get_returns(all_firms)

    reg = {}
    for name, df in dfs.items():
        reg[name] = run_regressions(df, returns)
        reg_path = OUT_DIR / f"{name}_gemma_sentiment_regressions.csv"
        reg[name].to_csv(reg_path, index=False)
        print(f"{name}: {len(reg[name])} regressions -> {reg_path}")

    t_crit = scipy_stats.norm.ppf(1 - gm.SIGNIFICANCE_LEVEL / 2)

    print("\n=== summary (t-stat of tone coefficient, per temperature) ===")
    for name, r in reg.items():
        print(f"\n-- {name} --")
        print(summarize(r, t_crit).to_string(index=False))

    print(f"\n=== KS test: results vs protocol, per temperature (alpha={gm.SIGNIFICANCE_LEVEL}) ===")
    ks_rows = []
    for temp in gm.TEMPERATURES:
        a = reg["results"].loc[reg["results"]["temperature"] == temp, "t"].values
        b = reg["protocol"].loc[reg["protocol"]["temperature"] == temp, "t"].values
        if len(a) < 2 or len(b) < 2:
            print(f"  temp={temp}: too few valid regressions to test (results n={len(a)}, protocol n={len(b)})")
            continue
        stat, p = scipy_stats.ks_2samp(a, b)
        ks_rows.append({"temperature": temp, "ks_stat": stat, "p_value": p})
        print(f"  temp={temp}: D={stat:.4f}, p={p:.4f}")
    pd.DataFrame(ks_rows).to_csv(OUT_DIR / "gemma_crosscheck_ks_test.csv", index=False)


if __name__ == "__main__":
    main()
