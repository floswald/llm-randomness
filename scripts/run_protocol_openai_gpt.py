#!/usr/bin/env python3
"""Part 2 -- Sentiment protocol, OpenAI GPT (single condition, no temperature
parameter exposed). Reproduces Figure 2.

Ported from the original notebook (no longer shipped). Makes paid API calls -- at the
default settings that's N_RUNS * (firm count) calls, billed to your OpenAI account.
See README.md.

Usage:
    export OPENAI_API_KEY=sk-...
    python scripts/run_protocol_openai_gpt.py
    python scripts/run_protocol_openai_gpt.py --n-runs 5 --filings-dir data/sec_filings/item1_and_item1a_excerpts
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm_randomness.paths import NO_EXCERPTS_HINT
from llm_randomness.providers import openai_gpt as oa


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""),
                    help="defaults to $OPENAI_API_KEY")
    p.add_argument("--model-id", default=oa.MODEL_ID)
    p.add_argument("--filings-dir", default=str(oa.FILINGS_DIR))
    p.add_argument("--results-dir", default=str(oa.RESULTS_DIR))
    p.add_argument("--n-runs", type=int, default=oa.N_RUNS, help="repeated calls per firm")
    p.add_argument("--max-workers", type=int, default=oa.MAX_WORKERS)
    p.add_argument("--skip-regression", action="store_true",
                    help="only run generation + combine, skip returns/regression/plot")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.api_key:
        raise SystemExit("OpenAI API key required: set OPENAI_API_KEY or pass --api-key")

    oa.MODEL_ID = args.model_id
    oa.MODEL_LABEL = oa.MODEL_ID
    oa.FILINGS_DIR = Path(args.filings_dir)
    oa.RESULTS_DIR = Path(args.results_dir)
    oa.MAX_WORKERS = args.max_workers
    oa.N_RUNS = args.n_runs  # no derived TOTAL_PER_FIRM here -- N_RUNS is read live

    n_files = len(list(oa.FILINGS_DIR.glob("*.txt")))
    print(f"{n_files} firm excerpts found at {oa.FILINGS_DIR.resolve()}")
    print(f"Results will be written to {oa.RESULTS_DIR.resolve()}")
    if n_files == 0:
        raise SystemExit(f"No excerpts found at {oa.FILINGS_DIR.resolve()}. {NO_EXCERPTS_HINT}")

    client = oa.build_client(args.api_key)
    oa.run_all(client)
    oa.combine_results()

    if not args.skip_regression:
        df, returns = oa.prepare_sentiment_frame()
        reg_df = oa.run_regressions(df, returns)
        oa.plot_tstat_distribution(reg_df)


if __name__ == "__main__":
    main()
