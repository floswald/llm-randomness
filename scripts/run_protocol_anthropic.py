#!/usr/bin/env python3
"""Sentiment protocol -- Anthropic Claude Opus, single condition.

Not part of the original paper's three figures -- a fourth provider added on request,
mirroring run_protocol_openai_gpt.py. Makes paid API calls -- at the default settings
that's N_RUNS * (firm count) calls, billed to your Anthropic account.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python scripts/run_protocol_anthropic.py
    python scripts/run_protocol_anthropic.py --n-runs 5 --filings-dir data/sec_filings/item1_and_item1a_excerpts
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm_randomness.paths import NO_EXCERPTS_HINT
from llm_randomness.providers import anthropic as claude


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api-key", default=os.environ.get("ANTHROPIC_API_KEY", ""),
                    help="defaults to $ANTHROPIC_API_KEY")
    p.add_argument("--model-id", default=claude.MODEL_ID)
    p.add_argument("--filings-dir", default=str(claude.FILINGS_DIR))
    p.add_argument("--results-dir", default=str(claude.RESULTS_DIR))
    p.add_argument("--n-runs", type=int, default=claude.N_RUNS, help="repeated calls per firm")
    p.add_argument("--max-workers", type=int, default=claude.MAX_WORKERS)
    p.add_argument("--skip-regression", action="store_true",
                    help="only run generation + combine, skip returns/regression/plot")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.api_key:
        raise SystemExit("Anthropic API key required: set ANTHROPIC_API_KEY or pass --api-key")

    claude.MODEL_ID = args.model_id
    claude.MODEL_LABEL = claude.MODEL_ID
    claude.FILINGS_DIR = Path(args.filings_dir)
    claude.RESULTS_DIR = Path(args.results_dir)
    claude.MAX_WORKERS = args.max_workers
    claude.N_RUNS = args.n_runs  # no derived TOTAL_PER_FIRM here -- N_RUNS is read live

    n_files = len(list(claude.FILINGS_DIR.glob("*.txt")))
    print(f"{n_files} firm excerpts found at {claude.FILINGS_DIR.resolve()}")
    print(f"Results will be written to {claude.RESULTS_DIR.resolve()}")
    if n_files == 0:
        raise SystemExit(f"No excerpts found at {claude.FILINGS_DIR.resolve()}. {NO_EXCERPTS_HINT}")

    client = claude.build_client(args.api_key)
    claude.run_all(client)
    claude.combine_results()

    if not args.skip_regression:
        df, returns = claude.prepare_sentiment_frame()
        reg_df = claude.run_regressions(df, returns)
        claude.plot_tstat_distribution(reg_df)


if __name__ == "__main__":
    main()
