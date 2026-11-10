#!/usr/bin/env python3
"""Referee comment #8 follow-ups (issues #11, #13): per model/condition,
(a) how big is the across-run spread of the tone coefficient relative to the
precision a single run itself reports (within-run standard error), and
(b) for DeepSeek at temperature=0.0 specifically, how far apart are the
distinct (coefficient, t-statistic) values that 200 "identical" runs
actually produce.

Reuses each provider's own digitize_sentiment/regress_one(_run) -- see each
module's docstring for why the three providers are NOT unified -- against
the canonical protocol data (protocol_data.py, shared Drive folder), joined
to the SAME cached returns Series already used by crosscheck_deepseek.py /
crosscheck_gemma.py, so results are directly comparable to those scripts.

Usage:
    python scripts/variance_diagnostics.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from llm_randomness.providers import deepseek as ds
from llm_randomness.providers import gemma as gm
from llm_randomness.providers import openai_gpt as gpt
from protocol_data import PROTOCOL_DEEPSEEK_DIR, PROTOCOL_GEMMA_DIR, PROTOCOL_GPT_DIR

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "crosscheck"
RETURNS_CACHE = OUT_DIR / "returns_2025.csv"


def load_csvs(protocol_dir: Path) -> pd.DataFrame:
    csv_files = sorted(p for p in protocol_dir.glob("*.csv") if not p.name.endswith(".tmp.csv"))
    return pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)


def get_returns(firms: list) -> pd.Series:
    cached = pd.read_csv(RETURNS_CACHE, index_col=0)["return"]
    missing = [f for f in firms if f not in cached.index]
    if missing:
        print(f"Fetching {len(missing)} firms missing from cache: {missing}")
        fresh = ds.fetch_returns(missing)
        cached = pd.concat([cached, fresh]).sort_index()
        cached.to_frame(name="return").to_csv(RETURNS_CACHE)
    print(f"Using returns from {RETURNS_CACHE} ({len(cached)} firms)")
    return cached


def regress_deepseek(returns: pd.Series) -> pd.DataFrame:
    df = load_csvs(PROTOCOL_DEEPSEEK_DIR)
    df["temperature"] = df["temperature"].astype(str)
    df["tone"] = df["output"].map(ds.digitize_sentiment)
    rows = [ds.regress_one(df, returns, t, run) for t in ds.TEMPERATURES for run in range(ds.N_RUNS)]
    return pd.DataFrame([r for r in rows if r is not None])


def regress_gpt(returns: pd.Series) -> pd.DataFrame:
    df = load_csvs(PROTOCOL_GPT_DIR)
    df["tone"] = df["output"].map(gpt.digitize_sentiment)
    runs = sorted(df["run"].unique())
    rows = [gpt.regress_one_run(df, returns, r) for r in runs]
    reg = pd.DataFrame([r for r in rows if r is not None])
    reg["temperature"] = "n/a"  # no temperature axis -- keep the summary table shape uniform
    return reg


def regress_gemma(returns: pd.Series) -> pd.DataFrame:
    df = load_csvs(PROTOCOL_GEMMA_DIR)
    df = df[df["temperature"].isin(gm.TEMPERATURES)]
    df = df.drop_duplicates(subset=["firm", "temperature", "run"])
    df["tone"] = df["output"].map(gm.digitize_sentiment)
    rows = [gm.regress_one_run(df, returns, t, run) for t in gm.TEMPERATURES for run in range(gm.N_RUNS)]
    return pd.DataFrame([r for r in rows if r is not None])


def variance_summary(name: str, reg_df: pd.DataFrame) -> pd.DataFrame:
    """#11: SD(coef) across runs, relative to the MEAN of each run's own
    within-run standard error (not the SD of the se column -- the referee's
    question is about the gap between across-run spread and what a single
    run's own precision estimate would lead you to expect)."""
    out = []
    for cond, sub in reg_df.groupby("temperature"):
        coef_std = sub["coef"].std()
        se_mean = sub["se"].mean()
        out.append({
            "model": name, "condition": cond, "n_runs": len(sub),
            "coef_std_across_runs": coef_std,
            "mean_within_run_se": se_mean,
            "ratio_coefSD_over_meanSE": coef_std / se_mean if se_mean else float("nan"),
        })
    return pd.DataFrame(out)


def deepseek_zero_temp_spread(reg_df: pd.DataFrame):
    """#13: distinct (coef, t) values at DeepSeek temperature=0.0, and how far
    apart they are. Distinctness arises purely from the 2 firms known to flip
    label at T=0 (see label_instability.py) -- 200 'identical' runs collapse
    onto a handful of distinct regression outcomes, not 200 different ones."""
    sub = reg_df[reg_df["temperature"] == "0.0"]
    distinct = sub[["coef", "t"]].drop_duplicates().sort_values("coef").reset_index(drop=True)
    distinct["n_runs_with_this_value"] = [
        ((sub["coef"] == row.coef) & (sub["t"] == row.t)).sum() for row in distinct.itertuples()
    ]
    print(f"\n=== DeepSeek, temperature=0.0: {len(distinct)} distinct (coef, t) values "
          f"across {len(sub)} runs ===")
    print(distinct.to_string(index=False))
    print(f"\ncoef range: {distinct['coef'].max() - distinct['coef'].min():.6f} "
          f"({distinct['coef'].min():.6f} to {distinct['coef'].max():.6f})")
    print(f"t range:    {distinct['t'].max() - distinct['t'].min():.4f} "
          f"({distinct['t'].min():.4f} to {distinct['t'].max():.4f})")
    return distinct


def main():
    all_firms = sorted({p.stem for p in PROTOCOL_DEEPSEEK_DIR.glob("*.csv")}
                        | {p.stem for p in PROTOCOL_GPT_DIR.glob("*.csv")}
                        | {p.stem for p in PROTOCOL_GEMMA_DIR.glob("*.csv")})
    returns = get_returns(all_firms)

    reg_ds = regress_deepseek(returns)
    reg_gpt = regress_gpt(returns)
    reg_gm = regress_gemma(returns)

    summary = pd.concat([
        variance_summary("deepseek-v4-pro", reg_ds),
        variance_summary("gpt-5.6-luna", reg_gpt),
        variance_summary("gemma-4-26b", reg_gm),
    ], ignore_index=True)

    pd.set_option("display.width", 160)
    print("\n=== #11: across-run coefficient SD vs mean within-run SE ===")
    print(summary.to_string(index=False))

    out_path = OUT_DIR / "variance_diagnostics.csv"
    summary.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")

    distinct = deepseek_zero_temp_spread(reg_ds)
    distinct.to_csv(OUT_DIR / "deepseek_temp0_distinct_values.csv", index=False)


if __name__ == "__main__":
    main()
