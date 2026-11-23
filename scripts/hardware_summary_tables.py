#!/usr/bin/env python3
"""Two summary tables for the Gemma hardware campaign (data/protocol_results/gemma_hardware/, PR #25/#28/#33,
HARDWARE-GEMMA-REPORTING.md), for the package README:

1. variance diagnostics per machine -- SD(coef) across runs relative to mean within-run
   SE, firms-ever-flip-label (/100), mean pairwise run agreement (%) -- same three
   diagnostics as the R1 table (overleaf/MS_submission/R1-comment8.tex), but rows are
   hardware machines instead of models.
2. label-instability per machine -- K (firms ever disagreeing with their own majority
   vote), k (typical-run disagreement), mean pairwise run agreement (%) -- reuses
   scripts/label_instability.py's analyze() directly, fed from each run's
   gemma_200runs_2temps_combined.csv (the raw per-firm results_gemma/ dirs are only on
   the run/<run-id> provenance branches, not on main).

Does no computation beyond what label_instability.py's analyze() and plain
pandas aggregation already do -- only loops over machines and formats. Writes two CSVs
and prints two Markdown tables (paste target: README.md, "Gemma Results on different
Hardware" section).

Usage:
    python scripts/hardware_summary_tables.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_instability import analyze  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HARDWARE_DIR = ROOT / "data" / "protocol_results" / "gemma_hardware"
OUT_DIR = ROOT / "data" / "crosscheck"
RNG_SEED = 0
TEMPERATURES = [0.0, 1.5]

# run-id -> short display label used in the README tables
MACHINES = {
    "PTL11077-M1Pro10c-gemma-2026-11-13": "PTL11077 (M1 Pro) -- reference",
    "PCPEM52119-M4-gemma-2026-11-13": "PCPEM52119 (M4)",
    "il-lv39-m1-m4max40c-gemma-2026-11-13T1511": "il-lv39 (M4 Max)",
    "cbsugpu06-A40-gemma-2026-11-13T1515": "cbsugpu06 (A40)",
    "cv-ai-RTX3060x2-gemma-2026-11-13T1546": "cv-ai (RTX 3060 x2)",
    "cbsugpu06-A40x2-gemma-2026-11-16T2055": "cbsugpu06 (A40 x2)",
    "cbsugpu10-A6000-gemma-2026-11-13T1515": "cbsugpu10 (RTX 6000 Ada)",
    "cv-ai-RTX3060x2-gemma-2026-11-16T1504": "cv-ai (RTX 3060 x2, re-run)",
}

DASH = "--"


def load_combined(run_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(run_dir / "gemma_200runs_2temps_combined.csv")
    df["output"] = df["output"].astype(str).str.strip().str.lower()
    df = df[df["question"] == "sentiment"]
    df = df[df["temperature"].isin(TEMPERATURES)]
    df = df.drop_duplicates(subset=["firm", "temperature", "run"])
    return df


def variance_row(run_id: str, run_dir: Path) -> dict:
    reg = pd.read_csv(run_dir / "gemma_sentiment_regressions.csv")
    row = {"run_id": run_id, "label": MACHINES.get(run_id, run_id)}
    for t in TEMPERATURES:
        sub = reg[reg["temperature"] == t]
        if sub.empty or sub["coef"].isna().all():
            row[f"ratio_T{t}"] = None
            continue
        sd_coef = sub["coef"].std(ddof=0)
        mean_se = sub["se"].mean()
        row[f"ratio_T{t}"] = sd_coef / mean_se if mean_se else float("nan")
    return row


def label_rows(run_id: str, run_dir: Path, rng: np.random.Generator) -> list:
    df = load_combined(run_dir)
    rows = []
    for t in TEMPERATURES:
        sub = df[df["temperature"] == t]
        if sub.empty:
            continue
        n_runs = sub["run"].nunique()
        result = analyze(f"{run_id} (T={t})", sub, n_runs, rng)
        result["run_id"] = run_id
        result["label"] = MACHINES.get(run_id, run_id)
        result["temperature"] = t
        rows.append(result)
    return rows


def fmt_ratio(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return DASH
    return "$<0.001$" if v < 1e-6 else f"{v:.3f}"


def build_variance_table(rows: list) -> str:
    lines = [
        "| Machine | SD(coef)/mean SE, T=0 | SD(coef)/mean SE, T=1.5 |",
        "|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['label']} | {fmt_ratio(r['ratio_T0.0'])} | {fmt_ratio(r['ratio_T1.5'])} |")
    return "\n".join(lines)


def build_label_table(rows: list) -> str:
    by_machine = {}
    for r in rows:
        by_machine.setdefault(r["run_id"], {})[r["temperature"]] = r

    lines = [
        "| Machine | K (T=0) | k (T=0) | Agreement % (T=0) | K (T=1.5) | k (T=1.5) | Agreement % (T=1.5) |",
        "|---|---|---|---|---|---|---|",
    ]
    for run_id, label in MACHINES.items():
        d = by_machine.get(run_id, {})
        r0, r1 = d.get(0.0), d.get(1.5)
        def cell(r, key, fmt="{}"):
            return fmt.format(r[key]) if r is not None else DASH
        lines.append(
            f"| {label} | {cell(r0, 'firms_ever_disagreeing_K')} | {cell(r0, 'typical_run_disagreement_k')} | "
            f"{cell(r0, 'mean_pairwise_run_agreement_pct', '{:.1f}')} | "
            f"{cell(r1, 'firms_ever_disagreeing_K')} | {cell(r1, 'typical_run_disagreement_k')} | "
            f"{cell(r1, 'mean_pairwise_run_agreement_pct', '{:.1f}')} |"
        )
    return "\n".join(lines)


def main():
    rng = np.random.default_rng(RNG_SEED)
    variance_rows, label_rows_all = [], []

    for run_id in MACHINES:
        run_dir = HARDWARE_DIR / run_id
        if not run_dir.is_dir():
            print(f"skipping {run_id}: directory not found")
            continue
        variance_rows.append(variance_row(run_id, run_dir))
        label_rows_all.extend(label_rows(run_id, run_dir, rng))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(variance_rows).to_csv(OUT_DIR / "hardware_variance_diagnostics.csv", index=False)
    pd.DataFrame(label_rows_all).to_csv(OUT_DIR / "hardware_label_instability.csv", index=False)

    print("## Variance diagnostics across machines\n")
    print(build_variance_table(variance_rows))
    print("\n## Label instability across machines\n")
    print(build_label_table(label_rows_all))
    print(f"\nSaved to {OUT_DIR / 'hardware_variance_diagnostics.csv'} and "
          f"{OUT_DIR / 'hardware_label_instability.csv'}")


if __name__ == "__main__":
    main()
