#!/usr/bin/env python3
"""Part 2 -- Sentiment protocol, Gemma run locally via MLX (two temperature
conditions). Reproduces Figure 3 (right).

Ported from notebooks/run_protocol_gemma.ipynb. Apple Silicon only -- MLX is Mac-only.
Requires mlx, mlx-vlm>=0.6.4, huggingface_hub (see requirements.txt's platform-marked
lines). Downloads the pinned unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit weights on first
run (~15GB). See README.md.

Usage:
    python scripts/run_protocol_gemma.py
    python scripts/run_protocol_gemma.py --n-runs 5 --corpus-dir ./item1_and_item1a_excerpts
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_randomness.providers import gemma as gm


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus-dir", default=str(ROOT / "item1_and_item1a_excerpts"))
    p.add_argument("--results-dir", default=str(ROOT / "results_gemma"))
    p.add_argument("--n-runs", type=int, default=gm.N_RUNS, help="repeated calls per firm PER TEMPERATURE")
    p.add_argument("--skip-regression", action="store_true",
                    help="only run generation + combine, skip returns/regression/plot")
    return p.parse_args()


def main():
    args = parse_args()

    gm.ROOT = ROOT
    gm.CORPUS_DIR = Path(args.corpus_dir)
    gm.RESULTS_DIR = Path(args.results_dir)
    gm.N_RUNS = args.n_runs
    # TOTAL_PER_FIRM is derived at import time -- must be recomputed in lockstep, or a
    # short run (e.g. --n-runs 1 for a smoke test) can never reach "complete".
    gm.TOTAL_PER_FIRM = len(gm.QUESTIONS) * len(gm.TEMPERATURES) * gm.N_RUNS

    n_files = len(list(gm.CORPUS_DIR.glob("*.txt")))
    print(f"{n_files} firm excerpts found at {gm.CORPUS_DIR.resolve()}")
    print(f"Results will be written to {gm.RESULTS_DIR.resolve()}")
    if n_files == 0:
        raise SystemExit(f"No excerpts found at {gm.CORPUS_DIR.resolve()}")

    gm.run_all()
    gm.combine_results()

    if not args.skip_regression:
        sent_df, returns = gm.prepare_sentiment_frame()
        reg_df = gm.run_regressions(sent_df, returns)
        gm.plot_tstat_distributions(reg_df)


if __name__ == "__main__":
    main()
