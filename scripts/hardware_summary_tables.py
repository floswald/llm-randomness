#!/usr/bin/env python3
"""Three summary tables for the Gemma hardware campaign (data/protocol_results/gemma_hardware/, PR #25/#28/#33,
HARDWARE-GEMMA-REPORTING.md), for the paper's hardware appendix:

1. variance diagnostics per machine -- SD(coef) across runs relative to mean within-run
   SE, firms-ever-flip-label (/100), mean pairwise run agreement (%) -- same three
   diagnostics as the R1 table (tables/variance_diagnostics.tex), but rows are
   hardware machines instead of models.
2. label-instability per machine -- K (firms ever disagreeing with their own majority
   vote), k (typical-run disagreement), mean pairwise run agreement (%) -- reuses
   scripts/label_instability.py's analyze() directly, fed from each run's
   gemma_200runs_2temps_combined.csv (the raw per-firm results_gemma/ dirs are only on
   the run/<run-id> provenance branches, not on main).

3. headline results per machine -- the tone coefficient at T=0 and the mean and SD of
   the coefficient across runs at T=1.5, from each run's gemma_sentiment_regressions.csv.

Does no computation beyond what label_instability.py's analyze() and plain
pandas aggregation already do -- only loops over machines and formats. Writes two CSVs
to data/crosscheck/ and the three LaTeX tables of the paper's hardware appendix to
tables/: hardware_results.tex (tab:hardware), hardware_variance_diagnostics.tex
(tab:hardware-variance) and hardware_label_instability.tex (tab:hardware-label). Each
holds only the tabular; the caption and notes stay in the paper.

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
TABLES_DIR = ROOT / "tables"
RNG_SEED = 0
TEMPERATURES = [0.0, 1.5]

# run-id -> short display label used in the tables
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

# Footnote marks in the LaTeX tables; the paper's \TABLE notes explain them.
NO_ESTIMATE_MARK = "a"   # all T=0 outputs identical: no tone variance, regression not identified
FOOTNOTES_T0 = {"cbsugpu06-A40x2-gemma-2026-11-16T2055": "b"}   # byte-identical to the single-A40 run
# The results table names the split explicitly, since its footnote b refers to it
RESULTS_LABELS = {"cbsugpu06-A40x2-gemma-2026-11-16T2055": "cbsugpu06 (A40 x2, split)"}


def tex_label(label: str) -> str:
    return label.replace(" -- ", " --- ").replace(" x2", r" $\times$2")


def tex_num(v: float, digits: int = 4) -> str:
    return f"${v:.{digits}f}$"


def headline_row(run_id: str, run_dir: Path) -> dict:
    reg = pd.read_csv(run_dir / "gemma_sentiment_regressions.csv")
    row = {"run_id": run_id, "label": MACHINES.get(run_id, run_id)}
    for t in TEMPERATURES:
        coef = reg.loc[reg["temperature"] == t, "coef"].dropna()
        row[f"coef_mean_T{t}"] = coef.mean() if len(coef) else None
        row[f"coef_sd_T{t}"] = coef.std(ddof=1) if len(coef) > 1 else None   # sample SD, as in the paper
    return row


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


def tex_tabular(colspec: str, header: str, body: list) -> str:
    return "\n".join([
        f"% Auto-generated by scripts/hardware_summary_tables.py -- do not edit by hand.",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
        *[line + " \\\\" for line in body],
        "\\bottomrule",
        "\\end{tabular}",
        "",
    ])


def coef_cell(mean, sd) -> str:
    if mean is None or np.isnan(mean):
        return f"\\multicolumn{{1}}{{c}}{{$^{{{NO_ESTIMATE_MARK}}}$}}"
    sd_txt = "0" if sd < 1e-12 else f"{sd:.4f}"
    return f"{tex_num(mean)} ({sd_txt})"


def build_results_tex(rows: list) -> str:
    body = []
    for r in rows:
        t0 = coef_cell(r["coef_mean_T0.0"], r["coef_sd_T0.0"])
        mark = FOOTNOTES_T0.get(r["run_id"])
        if mark and not t0.startswith("\\multicolumn"):
            t0 += f"$^{{{mark}}}$"
        backend = "MLX" if r["run_id"].startswith(("PTL", "PCPEM", "il-lv")) else "CUDA"
        label = RESULTS_LABELS.get(r["run_id"], r["label"])
        body.append(f"{tex_label(label)} & {backend} & {t0} & "
                    f"{coef_cell(r['coef_mean_T1.5'], r['coef_sd_T1.5'])}")
    return tex_tabular("llcc", "Hardware & Backend & $T{=}0$ coefficient (SD) & "
                       "$T{=}1.5$ mean coefficient (SD)", body)


def tex_ratio(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return f"---$^{{{NO_ESTIMATE_MARK}}}$"
    return "$<0.001$" if v < 1e-6 else f"{v:.3f}"


def build_variance_tex(rows: list) -> str:
    body = [f"{tex_label(r['label'])} & {tex_ratio(r['ratio_T0.0'])} & {tex_ratio(r['ratio_T1.5'])}"
            for r in rows]
    return tex_tabular("lcc", "Machine & SD(coef)/mean SE, $T{=}0$ & SD(coef)/mean SE, $T{=}1.5$", body)


def build_label_tex(rows: list) -> str:
    by_machine = {}
    for r in rows:
        by_machine.setdefault(r["run_id"], {})[r["temperature"]] = r
    body = []
    for run_id, label in MACHINES.items():
        if run_id not in by_machine:
            continue
        cells = []
        for t in TEMPERATURES:
            r = by_machine[run_id].get(t)
            cells += ([DASH] * 3 if r is None else
                      [f"{r['firms_ever_disagreeing_K']}", f"{r['typical_run_disagreement_k']}",
                       f"{r['mean_pairwise_run_agreement_pct']:.1f}"])
        body.append(" & ".join([tex_label(label), *cells]))
    header = ("Machine & $K$ ($T{=}0$) & $k$ ($T{=}0$) & Agreement \\% ($T{=}0$) & "
              "$K$ ($T{=}1.5$) & $k$ ($T{=}1.5$) & Agreement \\% ($T{=}1.5$)")
    return tex_tabular("lcccccc", header, body)


def main():
    rng = np.random.default_rng(RNG_SEED)
    variance_rows, label_rows_all, headline_rows = [], [], []

    for run_id in MACHINES:
        run_dir = HARDWARE_DIR / run_id
        if not run_dir.is_dir():
            print(f"skipping {run_id}: directory not found")
            continue
        variance_rows.append(variance_row(run_id, run_dir))
        headline_rows.append(headline_row(run_id, run_dir))
        label_rows_all.extend(label_rows(run_id, run_dir, rng))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(variance_rows).to_csv(OUT_DIR / "hardware_variance_diagnostics.csv", index=False)
    pd.DataFrame(label_rows_all).to_csv(OUT_DIR / "hardware_label_instability.csv", index=False)

    TABLES_DIR.mkdir(exist_ok=True)
    for name, tex in [("hardware_results.tex", build_results_tex(headline_rows)),
                      ("hardware_variance_diagnostics.tex", build_variance_tex(variance_rows)),
                      ("hardware_label_instability.tex", build_label_tex(label_rows_all))]:
        (TABLES_DIR / name).write_text(tex)
        print(f"Wrote {TABLES_DIR / name}")

    print("## Variance diagnostics across machines\n")
    print(build_variance_table(variance_rows))
    print("\n## Label instability across machines\n")
    print(build_label_table(label_rows_all))
    print(f"\nSaved to {OUT_DIR / 'hardware_variance_diagnostics.csv'} and "
          f"{OUT_DIR / 'hardware_label_instability.csv'}")


if __name__ == "__main__":
    main()
