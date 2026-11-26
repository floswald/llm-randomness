#!/usr/bin/env python3
"""Copy a finished model run into data/protocol_results/, where the exhibits read it.

The protocol runners write to results_deepseek/, results_openai/ and results_gemma/,
so an interrupted run can resume. Once a run is complete, this script replaces the
deposited labels with it:

    deepseek   results_deepseek/*.csv -> protocol_results_deepseek_v4pro_sentiment/
    gpt        results_openai/*.csv   -> protocol_results_gpt56luna_sentiment/
    gemma      points gemma_hardware/REFERENCE_RUN at the given run folder, which
               run_protocol_gemma.py --output-dir has already written. The other
               runs in gemma_hardware/ stay where they are.

It refuses an incomplete run: every firm in the excerpt corpus needs a finished CSV
(DeepSeek, GPT) or rows in the combined CSV (Gemma).

Usage:
    python scripts/promote_labels.py deepseek
    python scripts/promote_labels.py gpt
    python scripts/promote_labels.py gemma <run-id>
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from llm_randomness.paths import EXCERPTS_DIR  # noqa: E402
from protocol_data import (GEMMA_COMBINED_CSV, GEMMA_HARDWARE_DIR,  # noqa: E402
                           GEMMA_REFERENCE_FILE, PROTOCOL_DEEPSEEK_DIR, PROTOCOL_GPT_DIR)

API_RUNS = {
    "deepseek": (ROOT / "results_deepseek", PROTOCOL_DEEPSEEK_DIR),
    "gpt": (ROOT / "results_openai", PROTOCOL_GPT_DIR),
}


def corpus_firms() -> set:
    firms = {p.stem for p in EXCERPTS_DIR.glob("*.txt")}
    if not firms:
        raise SystemExit(f"no excerpts in {EXCERPTS_DIR}")
    return firms


def promote_api(model: str):
    src, dst = API_RUNS[model]
    finished = {p.stem: p for p in src.glob("*.csv") if not p.name.endswith(".tmp.csv")}
    missing = sorted(corpus_firms() - set(finished))
    if missing:
        raise SystemExit(f"{src} is incomplete: no finished CSV for {len(missing)} firm(s), "
                         f"e.g. {missing[:5]}. Re-run the protocol to resume.")
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.csv"):
        old.unlink()
    for path in finished.values():
        shutil.copy2(path, dst / path.name)
    print(f"{len(finished)} firm CSVs: {src} -> {dst}")


def promote_gemma(run_id: str):
    run_dir = GEMMA_HARDWARE_DIR / run_id
    combined = run_dir / GEMMA_COMBINED_CSV
    if not combined.exists():
        raise SystemExit(f"{combined} does not exist")
    missing = sorted(corpus_firms() - set(pd.read_csv(combined, usecols=["firm"])["firm"]))
    if missing:
        raise SystemExit(f"{combined} is incomplete: no rows for {len(missing)} firm(s), "
                         f"e.g. {missing[:5]}. Re-run the protocol to resume.")
    GEMMA_REFERENCE_FILE.write_text(run_id + "\n")
    print(f"{GEMMA_REFERENCE_FILE} -> {run_id}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=["deepseek", "gpt", "gemma"])
    p.add_argument("run_id", nargs="?", help="gemma only: the folder in gemma_hardware/")
    args = p.parse_args()
    if args.model == "gemma":
        if not args.run_id:
            p.error("gemma needs a run_id")
        promote_gemma(args.run_id)
    else:
        promote_api(args.model)


if __name__ == "__main__":
    main()
