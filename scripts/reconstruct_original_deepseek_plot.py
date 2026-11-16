#!/usr/bin/env python3
"""Reverse-engineered reconstruction of overleaf/figures/deepseek_v4_pro_tstat_distribution.pdf,
in the NEW color palette. The current deepseek.py / run_protocol_deepseek.ipynb plotting code
(single-axis density + KDE overlay) does NOT reproduce that figure -- this script attempts to
match the published figure's actual style instead:

  - dual y-axis, each series normalized to percent-of-its-own-runs (not density)
  - plain histogram bars, no KDE curve
  - "temperature > 0.0" / "temperature = 0.0" legend wording (the published labels)

Built from the canonical protocol data (see protocol_data.py -- shared Google Drive folder, not
the local protocol_* dirs), which produces the same PDF t-stat range as the published figure,
confirming it's a plotting-code mismatch, not a data mismatch. See the GitHub issue filed against
this repo for the underlying report.

Usage:
    python scripts/reconstruct_original_deepseek_plot.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from llm_randomness.providers import deepseek as ds
from protocol_data import PROTOCOL_DEEPSEEK_DIR
from plot_style import (BLUE, ORANGE, GRIDLINE, TEXT_MUTED, TEXT_PRIMARY, SURFACE,
                         SIGNIFICANCE_LEVEL, FONT_SCALE, CRIT_LINEWIDTH,
                         apply_font_scale, style_axis, pct_ticks)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "figures"
RETURNS_CACHE = ROOT / "data" / "crosscheck" / "returns_2025.csv"

COND_COLORS = {"default": BLUE, "0.0": ORANGE}
BIN_WIDTH = 0.25
DEFAULT_TEMPERATURE = 1.0   # paper text, overleaf/MS_submission/MS_revision.tex:312 -- "one for DeepSeek" (API default
                             # when temperature is omitted from the request)


def main():
    import matplotlib.pyplot as plt
    from scipy import stats as scipy_stats

    apply_font_scale(plt)

    csv_files = sorted(p for p in PROTOCOL_DEEPSEEK_DIR.glob("*.csv") if not p.name.endswith(".tmp.csv"))
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df["temperature"] = df["temperature"].astype(str)
    df["tone"] = df["output"].map(ds.digitize_sentiment)

    returns = pd.read_csv(RETURNS_CACHE, index_col=0)["return"]
    missing = set(df["firm"].unique()) - set(returns.index)
    if missing:
        print(f"no cached return for {sorted(missing)} (delisted/no price data) -- dropped via inner join")

    rows = [ds.regress_one(df, returns, t, run) for t in ds.TEMPERATURES for run in range(ds.N_RUNS)]
    reg_df = pd.DataFrame([r for r in rows if r is not None])
    t_crit = scipy_stats.norm.ppf(1 - SIGNIFICANCE_LEVEL / 2)

    t_default = reg_df.loc[reg_df["temperature"] == "default", "t"].dropna().values
    t_zero = reg_df.loc[reg_df["temperature"] == "0.0", "t"].dropna().values

    lo = np.floor(min(t_default.min(), t_zero.min()) / BIN_WIDTH) * BIN_WIDTH
    hi = np.ceil(max(t_default.max(), t_zero.max()) / BIN_WIDTH) * BIN_WIDTH
    bins = np.arange(lo, hi + BIN_WIDTH, BIN_WIDTH)

    fig, ax1 = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    ax1.set_facecolor(SURFACE)
    ax2 = ax1.twinx()

    counts_default, _ = np.histogram(t_default, bins=bins)
    pct_default = counts_default / len(t_default) * 100
    ax1.bar(bins[:-1], pct_default, width=BIN_WIDTH, align="edge",
            color=COND_COLORS["default"], alpha=0.55, edgecolor=SURFACE, linewidth=0.5,
            label=f"temperature = {DEFAULT_TEMPERATURE}")

    counts_zero, _ = np.histogram(t_zero, bins=bins)
    pct_zero = counts_zero / len(t_zero) * 100
    ax2.bar(bins[:-1], pct_zero, width=BIN_WIDTH * 0.4, align="edge",
            color=COND_COLORS["0.0"], alpha=0.85, edgecolor=SURFACE, linewidth=0.5,
            label="temperature = 0.0")

    for crit in (-t_crit, t_crit):
        ax1.axvline(crit, color=TEXT_MUTED, linewidth=CRIT_LINEWIDTH, linestyle="--")
    ax1.axvline(0, color=TEXT_MUTED, linewidth=1)

    ax1.set_xlabel("t-statistic (sentiment coefficient)", color=TEXT_PRIMARY)
    ax1.set_ylabel(f"Percentage of runs (temperature = {DEFAULT_TEMPERATURE})", color=COND_COLORS["default"])
    ax2.set_ylabel("Percentage of runs (temperature = 0)", color=COND_COLORS["0.0"])
    ax1.tick_params(axis="y", colors=COND_COLORS["default"])
    ax2.tick_params(axis="y", colors=COND_COLORS["0.0"])

    left_max = np.ceil(pct_default.max() / 4) * 4
    pct_ticks(ax1, np.arange(0, left_max + 4, 4))
    pct_ticks(ax2, [0, 10, 20, 40, 60, 80])
    style_axis(ax1)
    ax2.spines["top"].set_visible(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    legend = ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True,
                         facecolor="white", edgecolor=GRIDLINE, framealpha=1.0, fontsize=9 * FONT_SCALE)
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)

    plt.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = OUT_DIR / "deepseek_v4_pro_tstat_distribution_dualaxis_reconstruction.pdf"
    plt.savefig(fig_path, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.05)
    plt.savefig(fig_path.with_suffix(".png"), dpi=150, facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.05)
    print(f"Saved reconstruction to {fig_path}")


if __name__ == "__main__":
    main()
