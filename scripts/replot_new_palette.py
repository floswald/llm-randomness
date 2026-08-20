#!/usr/bin/env python3
"""Regenerate the deepseek + gpt t-stat figures with the new color palette, from the
canonical protocol data (see protocol_data.py -- shared Google Drive folder, not the
local protocol_* dirs, which are just ad-hoc local copies). Writes into
figures_new_palette/ only -- never touches MS_submission/figures/ or reruns paid
API calls / refetches returns (returns come from the crosscheck cache).

Usage:
    python scripts/replot_new_palette.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from llm_randomness.providers import deepseek as ds
from llm_randomness.providers import openai_gpt as gpt
from protocol_data import GPT_MODEL_ID, PROTOCOL_DEEPSEEK_DIR, PROTOCOL_GPT_DIR

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "figures_new_palette"
RETURNS_CACHE = ROOT / "data" / "crosscheck" / "returns_2025.csv"


def _load_raw(protocol_dir: Path, digitize) -> pd.DataFrame:
    csv_files = sorted(p for p in protocol_dir.glob("*.csv") if not p.name.endswith(".tmp.csv"))
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df["tone"] = df["output"].map(digitize)
    return df


def _returns_for(firms: set) -> pd.Series:
    returns = pd.read_csv(RETURNS_CACHE, index_col=0)["return"]
    missing = firms - set(returns.index)
    if missing:
        print(f"no cached return for {sorted(missing)} (delisted/no price data) -- dropped via inner join")
    return returns


def replot_deepseek():
    df = _load_raw(PROTOCOL_DEEPSEEK_DIR, ds.digitize_sentiment)
    df["temperature"] = df["temperature"].astype(str)
    returns = _returns_for(set(df["firm"].unique()))

    rows = [ds.regress_one(df, returns, t, run) for t in ds.TEMPERATURES for run in range(ds.N_RUNS)]
    reg_df = pd.DataFrame([r for r in rows if r is not None])
    print(f"deepseek: {len(reg_df)}/{len(ds.TEMPERATURES) * ds.N_RUNS} regressions")

    ds.RESULTS_DIR = OUT_DIR / "deepseek_dummy"   # only .parent is used, for fig_path
    ds.MODEL_ID = "deepseek-v4-pro"
    ds.MODEL_LABEL = ds.MODEL_ID
    ds.plot_tstat_distribution(reg_df)


def replot_gpt():
    df = _load_raw(PROTOCOL_GPT_DIR, gpt.digitize_sentiment)
    returns = _returns_for(set(df["firm"].unique()))

    runs = sorted(df["run"].unique())
    reg_rows = [gpt.regress_one_run(df, returns, r) for r in runs]
    reg_df = pd.DataFrame([r for r in reg_rows if r is not None])
    print(f"gpt: {len(reg_df)}/{len(runs)} runs produced a valid regression")

    gpt.RESULTS_DIR = OUT_DIR / "gpt_dummy"
    gpt.MODEL_ID = GPT_MODEL_ID   # PROTOCOL_GPT_DIR's folder name says "sol" but the data is
                                   # actually gpt-5.6-luna -- see protocol_data.py.
    gpt.MODEL_LABEL = gpt.MODEL_ID
    gpt.plot_tstat_distribution(reg_df)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    replot_deepseek()
    replot_gpt()
    print(f"\nNew-palette figures written to {OUT_DIR} -- MS_submission/figures/ untouched.")


if __name__ == "__main__":
    main()
