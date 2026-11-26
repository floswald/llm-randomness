#!/usr/bin/env python3
"""Label-instability counting exercise (raw outputs, no digitize_sentiment -- that
collapses unparseable/refused answers to neutral by design, which would erase real
churn). For each model/condition: how many firms ever get more than one distinct
label across the repeated runs, and how does that "ever disagrees" count compare to
what a single typical run would show you (the whole point: aggregate accuracy can
look stable while WHICH firms are mislabeled keeps changing).

Built-in check: deepseek at temperature=0.0 must show exactly 2 firms with more than
one distinct label -- overleaf/MS_submission/MS_revision.tex:328 states this explicitly ("among the 100
firms, two receive different sentiment classifications across repeated requests").
If this script doesn't reproduce that, something is wrong (bug, or data drifted since
the paper's numbers were pulled) and the rest of the output should not be trusted.

Usage:
    python scripts/label_instability.py
    python scripts/label_instability.py --gemma-dir data/protocol_results/gemma_hardware/RUN
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from protocol_data import PROTOCOL_DEEPSEEK_DIR, PROTOCOL_GEMMA_DIR, PROTOCOL_GPT_DIR, load_results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gemma-dir", default=str(PROTOCOL_GEMMA_DIR),
                   help="Gemma run folder or folder of per-firm CSVs (default: the M1 Pro reference run)")
    return p.parse_args()


def load_raw(protocol_dir: Path) -> pd.DataFrame:
    df = load_results(protocol_dir)
    df["output"] = df["output"].astype(str).str.strip().str.lower()
    return df


def mean_pairwise_agreement(sub: pd.DataFrame) -> float:
    """Average, over all run pairs, of the fraction of firms with the identical
    label. This is what a replicator actually experiences on rerun.

    Computed exactly rather than by sampling pairs: a firm whose label l appears
    in c_l of the n_runs runs agrees in sum_l c_l * (c_l - 1) / 2 of the
    n_runs * (n_runs - 1) / 2 pairs. A firm missing from a run agrees in no pair
    involving that run, just as a missing label never matches in a pairwise
    comparison."""
    n_runs = sub["run"].nunique()
    if n_runs < 2:
        return float("nan")
    n_firms = sub["firm"].nunique()
    counts = sub.groupby(["firm", "output"]).size()
    agreeing_pairs = (counts * (counts - 1) / 2).sum()
    return float(agreeing_pairs / (n_firms * n_runs * (n_runs - 1) / 2))


def analyze(name: str, sub: pd.DataFrame, n_runs: int) -> dict:
    n_firms = sub["firm"].nunique()
    per_firm = sub.groupby("firm")["output"]
    n_distinct = per_firm.nunique()
    unstable_firms = n_distinct[n_distinct > 1]
    K_ever_disagree = len(unstable_firms)

    modal = per_firm.agg(lambda s: s.value_counts().idxmax())
    disagree_counts = []
    for run, run_df in sub.groupby("run"):
        run_labels = run_df.set_index("firm")["output"]
        k = (run_labels != modal.reindex(run_labels.index)).sum()
        disagree_counts.append(k)
    typical_k = float(np.mean(disagree_counts))

    agreement = mean_pairwise_agreement(sub)

    return {
        "condition": name,
        "n_firms": n_firms,
        "n_runs": n_runs,
        "firms_ever_disagreeing_K": K_ever_disagree,
        "pct_firms_ever_disagreeing": K_ever_disagree / n_firms * 100,
        "typical_run_disagreement_k": round(typical_k, 2),
        "pct_typical_run_disagreement": typical_k / n_firms * 100,
        "mean_pairwise_run_agreement_pct": agreement * 100,
    }


def main():
    args = parse_args()
    rows = []

    # --- deepseek: two conditions, "default" and "0.0" ---
    df = load_raw(PROTOCOL_DEEPSEEK_DIR)
    df["temperature"] = df["temperature"].astype(str)
    for cond in ["default", "0.0"]:
        sub = df[df["temperature"] == cond]
        n_runs = sub["run"].nunique()
        rows.append(analyze(f"deepseek-v4-pro (temperature={cond})", sub, n_runs))

    # --- unit test: paper says exactly 2 firms disagree at deepseek temp=0.0 ---
    ds_zero_row = rows[-1]
    expected = 2
    got = ds_zero_row["firms_ever_disagreeing_K"]
    status = "PASS" if got == expected else "FAIL"
    print(f"[{status}] deepseek temp=0.0 firms-ever-disagreeing: got {got}, "
          f"paper (overleaf/MS_submission/MS_revision.tex:328) says {expected}")
    if status == "FAIL":
        print("  -> mismatch: either a bug here, or the protocol data has drifted "
              "since the paper's numbers were pulled. Treat everything below with caution.")
    print()

    # --- gpt: single condition, no temperature axis ---
    df = load_raw(PROTOCOL_GPT_DIR)
    n_runs = df["run"].nunique()
    rows.append(analyze("gpt-5.6-luna", df, n_runs))

    # --- gemma: filter to the two real conditions, dedupe (firm, temperature, run) --
    # raw folder has leftover 0.5/1.0 rows, non-sentiment questions (risk_topic/summary,
    # also present at temperature 0.0 and 1.0 -- must be dropped before dedup or their
    # free-text "output" can get kept over the real sentiment answer for that firm/run),
    # and triplicated ALB rows at 1.0 (see prior investigation) that must not leak in.
    df = load_raw(Path(args.gemma_dir))
    df = df[df["question"] == "sentiment"]
    df = df[df["temperature"].isin([0.0, 1.5])]
    df = df.drop_duplicates(subset=["firm", "temperature", "run"])
    for cond in [0.0, 1.5]:
        sub = df[df["temperature"] == cond]
        n_runs = sub["run"].nunique()
        rows.append(analyze(f"gemma-4-26b (temperature={cond})", sub, n_runs))

    result = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    print(result.to_string(index=False))

    out_path = Path(__file__).resolve().parent.parent / "data" / "crosscheck" / "label_instability.csv"
    result.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
