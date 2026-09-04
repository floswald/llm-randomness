#!/usr/bin/env python3
"""Prompt-engineering experiment -- Gemma-4 local, four prompts x two temperatures.

Companion to run_protocol_gemma.py. Same task, same pinned weights, but adds a
prompt axis (P0 baseline .. P3 rubric+few-shot) and records the model's
sentiment-token log-probabilities per (firm, prompt) so prompt sharpness can be
read directly off the logit margin. No API key, no cost -- Apple Silicon only.

Generation is resumable per (firm, prompt_id, question, temperature, run); an
interrupted run picks up where it stopped. temperature=0.0 gets 5 runs (asserted
deterministic), temperature=1.5 gets 200.

Usage:
    python scripts/run_protocol_gemma_prompteng.py
    python scripts/run_protocol_gemma_prompteng.py --limit 2        # smoke test
    python scripts/run_protocol_gemma_prompteng.py --skip-analysis
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm_randomness.providers import gemma_prompteng as gpe


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus-dir", default=str(gpe.CORPUS_DIR))
    p.add_argument("--results-dir", default=str(gpe.RESULTS_DIR))
    p.add_argument("--limit", type=int, default=None,
                   help="process only the N smallest-excerpt firms (smoke test)")
    p.add_argument("--runs-temp0", type=int, default=gpe.RUNS_PER_TEMP[0.0])
    p.add_argument("--runs-temp15", type=int, default=gpe.RUNS_PER_TEMP[1.5])
    p.add_argument("--skip-analysis", action="store_true",
                   help="generation only, skip the returns/regression/plot step")
    return p.parse_args()


def main():
    args = parse_args()

    gpe.CORPUS_DIR = Path(args.corpus_dir)
    gpe.RESULTS_DIR = Path(args.results_dir)
    gpe.LOGIT_CSV = gpe.RESULTS_DIR / "logit_margins.csv"
    gpe.RUNS_PER_TEMP = {0.0: args.runs_temp0, 1.5: args.runs_temp15}
    gpe.TOTAL_PER_FIRM = (len(gpe.PROMPTS) * len(gpe.QUESTIONS)
                          * sum(gpe.RUNS_PER_TEMP.values()))

    n_files = len(list(gpe.CORPUS_DIR.glob("*.txt")))
    print(f"{n_files} firm excerpts at {gpe.CORPUS_DIR.resolve()}")
    print(f"Results -> {gpe.RESULTS_DIR.resolve()}")
    print(f"Prompts: {list(gpe.PROMPTS)}   runs/temp: {gpe.RUNS_PER_TEMP}   "
          f"rows/firm: {gpe.TOTAL_PER_FIRM}")
    if n_files == 0:
        raise SystemExit(f"No excerpts at {gpe.CORPUS_DIR.resolve()}")

    gpe.run_all(limit=args.limit)

    if not args.skip_analysis:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import analyze_prompteng
        analyze_prompteng.run(results_dir=gpe.RESULTS_DIR)


if __name__ == "__main__":
    main()
