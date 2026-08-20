#!/usr/bin/env python3
"""Cross-check results_deepseek (freshly generated, local) against the canonical
protocol data behind the published figure (see protocol_data.py -- shared Google
Drive folder, not the local protocol_* dirs).

Both sources are regressed against the SAME cached returns Series, so any t-stat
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
from protocol_data import PROTOCOL_DEEPSEEK_DIR

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "crosscheck"
RETURNS_CACHE = OUT_DIR / "returns_2025.csv"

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
    if RETURNS_CACHE.exists():
        cached = pd.read_csv(RETURNS_CACHE, index_col=0)["return"]
        missing = [f for f in firms if f not in cached.index]
        if not missing:
            print(f"Using cached returns from {RETURNS_CACHE}")
            return cached
    print("Fetching returns (single fetch, shared by both sources)...")
    returns = ds.fetch_returns(sorted(set(firms)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    returns.to_frame(name="return").to_csv(RETURNS_CACHE)
    return returns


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

    plot_overlay(reg, t_crit)


def plot_overlay(reg: dict, t_crit: float):
    import matplotlib.pyplot as plt

    conditions = [ds.cond_label(t) for t in ds.TEMPERATURES]
    fig, axes = plt.subplots(1, len(conditions), figsize=(6 * len(conditions), 5),
                              facecolor=ds.SURFACE, sharex=True, sharey=True)
    if len(conditions) == 1:
        axes = [axes]

    style = {"protocol": {"linestyle": "-", "alpha": 0.45}, "results": {"linestyle": "--", "alpha": 0.25}}

    for ax, cond in zip(axes, conditions):
        ax.set_facecolor(ds.SURFACE)
        color = ds.COND_COLORS.get(cond, ds.TEXT_MUTED)
        for name in ("protocol", "results"):
            t_values = reg[name].loc[reg[name]["temperature"] == cond, "t"].dropna().values
            if len(t_values) == 0:
                continue
            ax.hist(t_values, bins=20, color=color, density=True, edgecolor=ds.SURFACE,
                    linewidth=1, label=f"{name} ({len(t_values)} runs)", **style[name])
        for crit in (-t_crit, t_crit):
            ax.axvline(crit, color=ds.TEXT_MUTED, linewidth=1, linestyle=":")
        ax.axvline(0, color=ds.TEXT_MUTED, linewidth=1)
        cond_display = "no temperature specified" if cond == "default" else f"temperature={cond}"
        ax.set_title(cond_display, color=ds.TEXT_PRIMARY, fontsize=11)
        ax.set_xlabel("t-statistic (tone coefficient)", color=ds.TEXT_PRIMARY)
        ax.grid(axis="y", color=ds.GRIDLINE, linewidth=1)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(ds.GRIDLINE)
        legend = ax.legend(loc="upper right", frameon=True, facecolor="white",
                            edgecolor=ds.GRIDLINE, framealpha=1.0, fontsize=9)
        for text in legend.get_texts():
            text.set_color(ds.TEXT_PRIMARY)

    axes[0].set_ylabel("density", color=ds.TEXT_PRIMARY)
    fig.suptitle("DeepSeek: results_deepseek vs protocol_results_deepseek_v4pro_sentiment",
                 color=ds.TEXT_PRIMARY, fontsize=12)
    plt.tight_layout()
    fig_path = OUT_DIR / "deepseek_crosscheck.pdf"
    plt.savefig(fig_path, facecolor=fig.get_facecolor())
    print(f"\nSaved overlay figure to {fig_path}")


if __name__ == "__main__":
    main()
