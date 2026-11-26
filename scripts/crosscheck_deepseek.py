#!/usr/bin/env python3
"""Cross-check results_deepseek (freshly generated, local) against the canonical
protocol data behind the published figure (see protocol_data.py --
data/protocol_results/).

Both sources are regressed against the SAME returns (data/yahoo_returns_annual.csv), so any t-stat
difference between them is attributable to LLM output drift alone -- not to returns
data pulled on a different day. Raw per-firm sentiment outputs are expected to
differ run-to-run (that's the paper's finding, not a bug here); the question this
script answers is whether the downstream statistical conclusion (t-stat spread,
significance rate, sign) still holds.

Usage:
    python scripts/crosscheck_deepseek.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from llm_randomness.providers import deepseek as ds
from llm_randomness.returns import fetch_returns
from protocol_data import PROTOCOL_DEEPSEEK_DIR

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "crosscheck"

SOURCES = {
    "results": ROOT / "results_deepseek",
    "protocol": PROTOCOL_DEEPSEEK_DIR,
}


def load_source(results_dir: Path) -> pd.DataFrame:
    csv_files = sorted(p for p in results_dir.glob("*.csv") if not p.name.endswith(".tmp.csv"))
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df["temperature"] = df["temperature"].astype(str)
    df["tone"] = df["output"].map(ds.digitize_sentiment)
    return df


def get_returns(firms: list) -> pd.Series:
    return fetch_returns(sorted(set(firms)))   # data/yahoo_returns_annual.csv, shared by both sources


def run_regressions(df: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    rows = [ds.regress_one(df, returns, t, run) for t in ds.TEMPERATURES for run in range(ds.N_RUNS)]
    return pd.DataFrame([r for r in rows if r is not None])


def summarize(reg_df: pd.DataFrame, t_crit: float) -> pd.DataFrame:
    out = []
    for cond, sub in reg_df.groupby("temperature"):
        t = sub["t"].values
        out.append({
            "temperature": cond, "n": len(t), "t_mean": t.mean(), "t_std": t.std(),
            "pct_significant": (np.abs(t) > t_crit).mean(), "pct_positive_sign": (t > 0).mean(),
        })
    return pd.DataFrame(out)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dfs = {name: load_source(path) for name, path in SOURCES.items()}
    all_firms = sorted(set().union(*[set(df["firm"]) for df in dfs.values()]))
    returns = get_returns(all_firms)

    reg = {}
    for name, df in dfs.items():
        reg[name] = run_regressions(df, returns)
        reg_path = OUT_DIR / f"{name}_deepseek_sentiment_regressions.csv"
        reg[name].to_csv(reg_path, index=False)
        print(f"{name}: {len(reg[name])} regressions -> {reg_path}")

    t_crit = scipy_stats.norm.ppf(1 - ds.SIGNIFICANCE_LEVEL / 2)

    print("\n=== summary (t-stat of tone coefficient, per condition) ===")
    summaries = {}
    for name, r in reg.items():
        s = summarize(r, t_crit)
        summaries[name] = s
        print(f"\n-- {name} --")
        print(s.to_string(index=False))

    print(f"\n=== KS test: results vs protocol, per condition (alpha={ds.SIGNIFICANCE_LEVEL}) ===")
    ks_rows = []
    for cond in [ds.cond_label(t) for t in ds.TEMPERATURES]:
        a = reg["results"].loc[reg["results"]["temperature"] == cond, "t"].values
        b = reg["protocol"].loc[reg["protocol"]["temperature"] == cond, "t"].values
        if len(a) == 0 or len(b) == 0:
            continue
        stat, p = scipy_stats.ks_2samp(a, b)
        ks_rows.append({"temperature": cond, "ks_stat": stat, "p_value": p})
        print(f"  {cond}: D={stat:.4f}, p={p:.4f} "
              f"({'distributions differ' if p < 0.05 else 'no significant difference'})")
    pd.DataFrame(ks_rows).to_csv(OUT_DIR / "deepseek_crosscheck_ks_test.csv", index=False)



if __name__ == "__main__":
    main()
