#!/usr/bin/env python3
"""Reconstruction of MS_submission/figures/gpt_56_luna_tstat_distribution.pdf in the new
palette/style (see plot_style.py). Published figure is single-axis (only one condition --
gpt has no temperature sweep), plain percentage-of-runs bars, no KDE. Built from
PROTOCOL_GPT_DIR (see protocol_data.py -- folder name says "sol" but the data is
gpt-5.6-luna, confirmed by user).

Usage:
    python scripts/reconstruct_gpt_plot.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from llm_randomness.providers import openai_gpt as gpt
from protocol_data import GPT_MODEL_ID, PROTOCOL_GPT_DIR
from plot_style import (BLUE, GRIDLINE, TEXT_MUTED, TEXT_PRIMARY, SURFACE,
                         SIGNIFICANCE_LEVEL, FONT_SCALE, CRIT_LINEWIDTH,
                         apply_font_scale, style_axis, pct_ticks)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "figures_new_palette"
RETURNS_CACHE = ROOT / "data" / "crosscheck" / "returns_2025.csv"
BIN_WIDTH = 0.25


def main():
    import matplotlib.pyplot as plt
    from scipy import stats as scipy_stats

    apply_font_scale(plt)

    csv_files = sorted(p for p in PROTOCOL_GPT_DIR.glob("*.csv") if not p.name.endswith(".tmp.csv"))
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df["tone"] = df["output"].map(gpt.digitize_sentiment)

    returns = pd.read_csv(RETURNS_CACHE, index_col=0)["return"]
    missing = set(df["firm"].unique()) - set(returns.index)
    if missing:
        print(f"no cached return for {sorted(missing)} (delisted/no price data) -- dropped via inner join")

    runs = sorted(df["run"].unique())
    reg_rows = [gpt.regress_one_run(df, returns, r) for r in runs]
    reg_df = pd.DataFrame([r for r in reg_rows if r is not None])
    print(f"{GPT_MODEL_ID}: {len(reg_df)}/{len(runs)} runs produced a valid regression")

    t_crit = scipy_stats.norm.ppf(1 - SIGNIFICANCE_LEVEL / 2)
    t_values = reg_df["t"].dropna().values

    lo = np.floor(t_values.min() / BIN_WIDTH) * BIN_WIDTH
    hi = np.ceil(t_values.max() / BIN_WIDTH) * BIN_WIDTH
    bins = np.arange(lo, hi + BIN_WIDTH, BIN_WIDTH)

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)

    counts, _ = np.histogram(t_values, bins=bins)
    pct = counts / len(t_values) * 100
    ax.bar(bins[:-1], pct, width=BIN_WIDTH, align="edge",
           color=BLUE, alpha=0.55, edgecolor=SURFACE, linewidth=0.5)

    for crit in (-t_crit, t_crit):
        ax.axvline(crit, color=TEXT_MUTED, linewidth=CRIT_LINEWIDTH, linestyle="--")
    ax.axvline(0, color=TEXT_MUTED, linewidth=1)

    ax.set_xlabel("t-statistic (sentiment coefficient)", color=TEXT_PRIMARY)
    ax.set_ylabel("Percentage of runs", color=TEXT_PRIMARY)

    top = np.ceil(pct.max() / 3) * 3
    pct_ticks(ax, np.arange(0, top + 3, 3))
    style_axis(ax)
    for spine in ("right",):
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = OUT_DIR / "gpt_56_luna_tstat_distribution_reconstruction.pdf"
    plt.savefig(fig_path, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.05)
    plt.savefig(fig_path.with_suffix(".png"), dpi=150, facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.05)
    print(f"Saved reconstruction to {fig_path}")


if __name__ == "__main__":
    main()
