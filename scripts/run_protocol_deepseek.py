#!/usr/bin/env python3
"""Part 2 -- Sentiment protocol, DeepSeek (two temperature conditions).
Reproduces Figure 3 (left).

Ported from the original notebook (no longer shipped). Makes paid API calls -- at the
default settings that's N_RUNS * 2 conditions * (firm count) calls, billed to your
DeepSeek account. See README.md.

Usage:
    export DEEPSEEK_API_KEY=sk-...
    python scripts/run_protocol_deepseek.py
    python scripts/run_protocol_deepseek.py --n-runs 5 --filings-dir data/sec_filings/item1_and_item1a_excerpts
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm_randomness.paths import NO_EXCERPTS_HINT
from llm_randomness.providers import deepseek as ds


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api-key", default=os.environ.get("DEEPSEEK_API_KEY", ""),
                    help="defaults to $DEEPSEEK_API_KEY")
    p.add_argument("--model-id", default=ds.MODEL_ID)
    p.add_argument("--filings-dir", default=str(ds.FILINGS_DIR))
    p.add_argument("--results-dir", default=str(ds.RESULTS_DIR))
    p.add_argument("--n-runs", type=int, default=ds.N_RUNS, help="repeated calls per firm PER CONDITION")
    p.add_argument("--max-workers", type=int, default=ds.MAX_WORKERS)
    p.add_argument("--skip-regression", action="store_true",
                    help="only run generation + combine, skip returns/regression/plot")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.api_key:
        raise SystemExit("DeepSeek API key required: set DEEPSEEK_API_KEY or pass --api-key")

    ds.MODEL_ID = args.model_id
    ds.MODEL_LABEL = ds.MODEL_ID
    ds.FILINGS_DIR = Path(args.filings_dir)
    ds.RESULTS_DIR = Path(args.results_dir)
    ds.MAX_WORKERS = args.max_workers
    ds.N_RUNS = args.n_runs
    # TOTAL_PER_FIRM is derived at import time -- must be recomputed in lockstep, or a
    # short run (e.g. --n-runs 1 for the golden fixture) can never reach "complete".
    ds.TOTAL_PER_FIRM = len(ds.QUESTIONS) * len(ds.TEMPERATURES) * ds.N_RUNS

    n_files = len(list(ds.FILINGS_DIR.glob("*.txt")))
    print(f"{n_files} firm excerpts found at {ds.FILINGS_DIR.resolve()}")
    print(f"Results will be written to {ds.RESULTS_DIR.resolve()}")
    if n_files == 0:
        raise SystemExit(f"No excerpts found at {ds.FILINGS_DIR.resolve()}. {NO_EXCERPTS_HINT}")

    client = ds.build_client(args.api_key)
    ds.run_all(client)
    ds.combine_results()

    if not args.skip_regression:
        df, returns = ds.prepare_sentiment_frame()
        reg_df = ds.run_regressions(df, returns)
        ds.plot_tstat_distribution(reg_df)


if __name__ == "__main__":
    main()
