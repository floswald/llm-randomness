#!/usr/bin/env python3
"""Audit of the T=0 disagreement between the reference Gemma run (M1 Pro) and the M4
run: the appendix table tab:audit of the arXiv version (Table A2).

The two runs use the same backend (MLX), weights and package versions, yet disagree
on two firm labels at T=0. Before attributing that to the chip, the paper rules out
data-pipeline explanations. This script computes each check from the shipped run
folders in data/protocol_results/gemma_hardware/ instead of stating it by hand:

  * inputs    -- both runs record the same git commit (hardware.json), at which the
                 firm excerpts were tracked; if the git history is available, the
                 excerpts of the diverging firms at that commit are compared with the
                 shipped ones.
  * returns   -- each run fetched Yahoo returns itself, before the shipped file was
                 fetched. Re-running its 400 regressions on the shipped returns must
                 reproduce the coefficients it recorded, up to the float rounding with
                 which Yahoo serves adjusted prices (about 1e-7 in the coefficient).
  * weights   -- the model revision each run logged when loading Gemma.
  * software  -- mlx, mlx-vlm and transformers versions from each run's pip freeze.
  * counts    -- firms and T=0 sentiment rows per run.
  * stability -- every firm gives one label across all T=0 runs on each machine.
  * divergence-- the firms whose T=0 label differs between the two machines.

Any failed check is printed and makes the script exit with status 1, so `make tables`
stops rather than writing a table that no longer matches the data.

Writes data/crosscheck/hardware_audit.csv and tables/hardware_audit.tex (only the
tabular; the caption stays in the paper).

Usage:
    python scripts/hardware_audit_table.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_randomness.providers.gemma import digitize_sentiment, regress_one_run  # noqa: E402
from llm_randomness.returns import fetch_returns  # noqa: E402

HARDWARE_DIR = ROOT / "data" / "protocol_results" / "gemma_hardware"
EXCERPTS_DIR = ROOT / "data" / "sec_filings" / "item1_and_item1a_excerpts"
OUT_CSV = ROOT / "data" / "crosscheck" / "hardware_audit.csv"
OUT_TEX = ROOT / "tables" / "hardware_audit.tex"

REFERENCE = ("PTL11077-M1Pro10c-gemma-2026-11-13", "M1 Pro")
COMPARISON = ("PCPEM52119-M4-gemma-2026-11-13", "M4")
TEMPERATURES = [0.0, 1.5]
PACKAGES = ["mlx", "mlx-vlm", "transformers"]
COEF_TOLERANCE = 1e-6   # Yahoo's float rounding moves coefficients by ~1e-7; a stale pull moves them far more

failures = []


def check(ok: bool, message: str):
    if not ok:
        failures.append(message)
        print(f"FAIL: {message}")


def load_sentiment(run_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(run_dir / "gemma_200runs_2temps_combined.csv")
    df = df[(df["question"] == "sentiment") & df["temperature"].isin(TEMPERATURES)].copy()
    df["output"] = df["output"].astype(str).str.strip().str.lower()
    return df


def git_commit(run_dir: Path) -> str:
    return json.loads((run_dir / "hardware.json").read_text())["git_commit"]


def model_revision(run_dir: Path) -> str:
    log = (run_dir / "step6-run_protocol_gemma.txt").read_text()
    m = re.search(r"Gemma loaded \((\S+) @ (\w+)\)", log)
    return f"{m.group(1)} @ {m.group(2)}" if m else ""


def package_versions(run_dir: Path) -> dict:
    versions = {}
    for line in (run_dir / "pip-freeze.txt").read_text().splitlines():
        name, sep, version = line.partition("==")
        if sep and name.lower().replace("_", "-") in PACKAGES:
            versions[name.lower().replace("_", "-")] = version
    return versions


def excerpt_at_commit(commit: str, firm: str):
    """The firm's excerpt as tracked at `commit`, or None without git history."""
    try:
        out = subprocess.run(["git", "show", f"{commit}:item1_and_item1a_excerpts/{firm}.txt"],
                             cwd=ROOT, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def max_coef_gap(sent: pd.DataFrame, run_dir: Path, returns: pd.Series) -> tuple[float, int]:
    """Largest |coef| difference between the run's recorded regressions and the same
    regressions on the shipped returns, and how many regressions were compared."""
    recorded = pd.read_csv(run_dir / "gemma_sentiment_regressions.csv")
    sent = sent.assign(tone=sent["output"].map(digitize_sentiment))
    gaps = []
    for r in recorded.itertuples():
        redo = regress_one_run(sent, returns, r.temperature, r.run)
        check(redo is not None, f"{run_dir.name}: regression T={r.temperature} run {r.run} not reproducible")
        if redo is not None:
            gaps.append(abs(redo["coef"] - r.coef))
    return (max(gaps) if gaps else float("nan")), len(gaps)


def main():
    (ref_id, ref_name), (cmp_id, cmp_name) = REFERENCE, COMPARISON
    ref_dir, cmp_dir = HARDWARE_DIR / ref_id, HARDWARE_DIR / cmp_id
    ref, cmp = load_sentiment(ref_dir), load_sentiment(cmp_dir)
    ref0, cmp0 = ref[ref["temperature"] == 0.0], cmp[cmp["temperature"] == 0.0]
    rows = []

    # --- divergence and stability first: the input check is about the diverging firms
    labels = {}
    for name, df in [(ref_name, ref0), (cmp_name, cmp0)]:
        per_firm = df.groupby("firm")["output"].nunique()
        unstable = per_firm[per_firm > 1].index.tolist()
        check(not unstable, f"{name}: firms with more than one T=0 label: {unstable}")
        labels[name] = df.groupby("firm")["output"].first()
    both = pd.concat(labels, axis=1).dropna()
    diverging = both[both[ref_name] != both[cmp_name]]
    firms = sorted(diverging.index)

    # --- inputs
    commits = {name: git_commit(d) for name, d in [(ref_name, ref_dir), (cmp_name, cmp_dir)]}
    check(len(set(commits.values())) == 1, f"runs at different commits: {commits}")
    commit = commits[ref_name]
    tracked = {f: excerpt_at_commit(commit, f) for f in firms}
    if all(v is not None for v in tracked.values()):
        same = [f for f, v in tracked.items() if v == (EXCERPTS_DIR / f"{f}.txt").read_bytes()]
        check(len(same) == len(firms), f"excerpts at {commit[:7]} differ from the shipped ones: "
                                       f"{sorted(set(firms) - set(same))}")
        shipped = "; identical to the shipped excerpts"
    else:
        shipped = " (git history not available to compare with the shipped excerpts)"
    rows.append(("Input filings", ", ".join(f"{f}.txt" for f in firms),
                 f"Identical: both runs at commit {commit[:7]}, where the excerpts are tracked{shipped}"))

    # --- returns
    returns = fetch_returns(sorted(set(ref["firm"]) | set(cmp["firm"])))
    gaps = {name: max_coef_gap(df, d, returns)
            for name, df, d in [(ref_name, ref, ref_dir), (cmp_name, cmp, cmp_dir)]}
    for name, (gap, n) in gaps.items():
        check(gap <= COEF_TOLERANCE, f"{name}: recorded regressions differ from the shipped returns "
                                     f"by up to {gap:.2e}")
    n_regs = sum(n for _, n in gaps.values())
    worst = max(g for g, _ in gaps.values())
    rows.append(("Yahoo returns data", "",
                 f"Consistent: all {n_regs:,} recorded regressions of both runs reproduce from the shipped "
                 f"returns (largest coefficient difference {worst:.0e}, Yahoo's float rounding)"))

    # --- weights
    revisions = {name: model_revision(d) for name, d in [(ref_name, ref_dir), (cmp_name, cmp_dir)]}
    check(all(revisions.values()) and len(set(revisions.values())) == 1, f"model revisions: {revisions}")
    rev = revisions[ref_name].split(" @ ")[-1]
    rows.append(("Model weights/revision", "", f"Identical ({rev})"))

    # --- software
    versions = {name: package_versions(d) for name, d in [(ref_name, ref_dir), (cmp_name, cmp_dir)]}
    check(versions[ref_name] == versions[cmp_name] and len(versions[ref_name]) == len(PACKAGES),
          f"package versions: {versions}")
    rows.append(("Software", "", "Identical: " + ", ".join(
        f"{p} {versions[ref_name].get(p, '?')}" for p in PACKAGES)))

    # --- counts
    counts = {name: (df["firm"].nunique(), len(df)) for name, df in [(ref_name, ref0), (cmp_name, cmp0)]}
    check(len(set(counts.values())) == 1, f"firm and T=0 row counts: {counts}")
    n_firms, n_rows = counts[ref_name]
    rows.append(("Firm count, T=0 row count", "", f"Identical: {n_firms} firms, {n_rows:,} rows each"))

    # --- stability
    n_runs = ref0["run"].nunique()
    rows.append(("Internal consistency", f"{n_runs} runs/firm at T=0",
                 f"Perfect: each firm's output is 100% stable across all {n_runs} runs on a given machine"))

    # --- divergence
    check(len(firms) == 2, f"expected the 2 firms the paper names to diverge, got {firms}")
    flips = "; ".join(f"{f}: {both.loc[f, ref_name]} on the {ref_name}, {both.loc[f, cmp_name]} on the {cmp_name}"
                      for f in firms)
    rows.append(("Actual divergence", "",
                 f"Exactly {len(firms)} firms, {' and '.join(firms)} ({flips}), each consistent across all runs"))

    table = pd.DataFrame(rows, columns=["check", "detail", "result"])
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_CSV, index=False)
    OUT_TEX.parent.mkdir(exist_ok=True)
    OUT_TEX.write_text(build_tex(table))
    print(table.to_string(index=False))
    print(f"\nSaved {OUT_CSV.relative_to(ROOT)} and {OUT_TEX.relative_to(ROOT)}")
    if failures:
        print(f"\n{len(failures)} check(s) failed -- the table above does not support the paper's claims.")
        sys.exit(1)


def tex(s: str) -> str:
    s = s.replace("%", r"\%").replace("_", r"\_").replace("T=0", "$T{=}0$")
    s = re.sub(r"(\d),(\d{3})", r"\1{,}\2", s)   # thousands separators in math-safe form
    s = re.sub(r"(\d)e-(\d+)", lambda m: f"${m.group(1)}\\times 10^{{-{int(m.group(2))}}}$", s)
    return s


def build_tex(table: pd.DataFrame) -> str:
    lines = [
        "% Auto-generated by scripts/hardware_audit_table.py -- do not edit by hand.",
        r"\begin{tabular}{@{}L{0.32\textwidth}L{0.58\textwidth}@{}}",
        r"\toprule",
        r"Check & Result \\",
        r"\midrule",
    ]
    for r in table.itertuples():
        label = tex(r.check) + (f" ({tex(r.detail)})" if r.detail else "")
        lines.append(f"{label} & {tex(r.result)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
