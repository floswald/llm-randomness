#!/usr/bin/env python3
"""Reconstruction of MS_submission/figures/Gemma_4_tstat_distribution.pdf in the new
palette/style (see plot_style.py). Published figure is dual-axis: temperature=1.5 as a
percentage histogram (left axis), temperature=0.0 as a single vertical line (right axis,
0-100%) since greedy decoding collapses to one deterministic t-statistic -- confirmed
in this data too (200/200 runs give the exact same t at temperature=0.0).

Built from PROTOCOL_GEMMA_DIR by default (see protocol_data.py); pass --results-dir to
point at any other directory of per-firm Gemma CSVs instead (e.g. a hardware-validation
run's results_gemma/).

Only question=="sentiment" rows are used for the regression -- PROTOCOL_GEMMA_DIR also
carries risk_topic/summary rows per firm/run (added after the original paper extraction),
which must be filtered out before digitizing/regressing or firms get double/triple
counted and the t-statistic is wrong. A hardware-validation run's results_gemma/ only
ever has sentiment rows, so this filter is a no-op there.

Usage:
    python scripts/reconstruct_gemma_plot.py
    python scripts/reconstruct_gemma_plot.py --results-dir results_hardware/RUN/results_gemma --out-dir figures_new_palette/RUN
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from llm_randomness.providers import gemma as gm
from protocol_data import PROTOCOL_GEMMA_DIR
from plot_style import (BLUE, ORANGE, GRIDLINE, TEXT_MUTED, TEXT_PRIMARY, SURFACE,
                         SIGNIFICANCE_LEVEL, FONT_SCALE, CRIT_LINEWIDTH,
                         apply_font_scale, style_axis, pct_ticks)

ROOT = Path(__file__).resolve().parent.parent
RETURNS_CACHE = ROOT / "data" / "crosscheck" / "returns_2025.csv"
BIN_WIDTH = 0.25


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default=str(PROTOCOL_GEMMA_DIR),
                   help="directory of per-firm Gemma sentiment CSVs (default: PROTOCOL_GEMMA_DIR)")
    p.add_argument("--out-dir", default=str(ROOT / "figures_new_palette"),
                   help="where to write the reconstruction PDF/PNG (default: figures_new_palette/)")
    return p.parse_args()


def main():
    import matplotlib.pyplot as plt
    from scipy import stats as scipy_stats

    args = parse_args()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)

    apply_font_scale(plt)

    csv_files = sorted(p for p in results_dir.glob("*.csv") if not p.name.endswith(".tmp.csv"))
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df = df[df["question"] == "sentiment"].copy()
    df["tone"] = df["output"].map(gm.digitize_sentiment)

    returns = pd.read_csv(RETURNS_CACHE, index_col=0)["return"]
    missing = set(df["firm"].unique()) - set(returns.index)
    if missing:
        print(f"no cached return for {sorted(missing)} (delisted/no price data) -- dropped via inner join")

    rows = [gm.regress_one_run(df, returns, t, run) for t in gm.TEMPERATURES for run in range(gm.N_RUNS)]
    reg_df = pd.DataFrame([r for r in rows if r is not None])
    t_crit = scipy_stats.norm.ppf(1 - SIGNIFICANCE_LEVEL / 2)

    t_high = reg_df.loc[reg_df["temperature"] == 1.5, "t"].dropna().values
    t_zero = reg_df.loc[reg_df["temperature"] == 0.0, "t"].dropna().values
    zero_unique = np.unique(t_zero)
    print(f"temperature=1.5: {len(t_high)} runs, {len(np.unique(t_high))} distinct t")
    print(f"temperature=0.0: {len(t_zero)} runs, {len(zero_unique)} distinct t "
          f"{'(deterministic)' if len(zero_unique) == 1 else ''}")

    lo = np.floor(min(t_high.min(), t_zero.min()) / BIN_WIDTH) * BIN_WIDTH
    hi = np.ceil(max(t_high.max(), t_zero.max()) / BIN_WIDTH) * BIN_WIDTH
    bins = np.arange(lo, hi + BIN_WIDTH, BIN_WIDTH)

    fig, ax1 = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    ax2 = ax1.twinx()

    counts_high, _ = np.histogram(t_high, bins=bins)
    pct_high = counts_high / len(t_high) * 100
    ax1.bar(bins[:-1], pct_high, width=BIN_WIDTH, align="edge",
            color=BLUE, alpha=0.55, edgecolor=SURFACE, linewidth=0.5, label="temperature = 1.5")

    # temperature=0.0: one bar per distinct value (usually just one -- deterministic)
    for val in zero_unique:
        pct_val = (t_zero == val).mean() * 100
        ax2.bar([val], [pct_val], width=BIN_WIDTH * 0.4, align="center",
                color=ORANGE, alpha=0.85, edgecolor=SURFACE, linewidth=0.5)
    from matplotlib.patches import Patch
    zero_legend_patch = Patch(color=ORANGE, alpha=0.85, label="temperature = 0.0")

    if len(zero_unique) == 1:
        ax2.text(zero_unique[0] + 0.15, 55, f"t = {zero_unique[0]:.3f}\n(deterministic)",
                  color=ORANGE, fontsize=9 * FONT_SCALE, va="center")

    for crit in (-t_crit, t_crit):
        ax1.axvline(crit, color=TEXT_MUTED, linewidth=CRIT_LINEWIDTH, linestyle="--")
    ax1.axvline(0, color=TEXT_MUTED, linewidth=1)

    ax1.set_xlabel("t-statistic (sentiment coefficient)", color=TEXT_PRIMARY)
    ax1.set_ylabel("Percentage of runs (temperature = 1.5)", color=BLUE)
    ax2.set_ylabel("Percentage of runs (temperature = 0)", color=ORANGE)
    ax1.tick_params(axis="y", colors=BLUE)
    ax2.tick_params(axis="y", colors=ORANGE)

    left_max = np.ceil(pct_high.max() / 20) * 20
    pct_ticks(ax1, np.arange(0, left_max + 20, 20))
    pct_ticks(ax2, [0, 20, 40, 60, 80, 100])
    style_axis(ax1)
    ax2.spines["top"].set_visible(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    legend = ax1.legend(lines1 + [zero_legend_patch], labels1 + [zero_legend_patch.get_label()],
                         loc="upper right", frameon=True, facecolor="white", edgecolor=GRIDLINE,
                         framealpha=1.0, fontsize=9 * FONT_SCALE)
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "Gemma_4_tstat_distribution_reconstruction.pdf"
    plt.savefig(fig_path, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.05)
    plt.savefig(fig_path.with_suffix(".png"), dpi=150, facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.05)
    print(f"Saved reconstruction to {fig_path}")


if __name__ == "__main__":
    main()
