#!/usr/bin/env python3
"""CUDA/Linux leg of the Gemma cross-config robustness check (referee
comment #14, infra from issue #17). Companion to run_protocol_gemma.py's
MLX/macOS leg -- together the two show whether Gemma-4-26B-A4B stays
internally deterministic within a config while disagreeing ACROSS configs
(device, library, precision/quantization, batch size), rather than only
establishing determinism for the one macOS/MLX setup the paper's own
Figure 3 (right) used.

Not the paper's 100-firm x 200-run protocol -- see gemma_cuda.py's
docstring for why this intentionally runs a small grid on one firm instead.

Runs bare-metal in a plain venv (see README's Reproducibility section) --
no Docker required, verified live by @larsvilhuber on 2x RTX 3060 (24GB
total): only 4bit/batch_size=1 fit there, the rest hit CUDA OOM, which is
why a failing config is now recorded in manifest.json instead of crashing
the whole run (see `failed` below). Single 48GB cards (A40, RTX 6000/A6000
Ada) should additionally clear 8bit (~28GB) without needing device="auto"
to split across GPUs at all; bf16 (~50GB+ unquantized) is still tight even
there. 16GB cards (P100) are below the 2x RTX 3060 case per-GPU, so pass
--device auto on a dual-P100 node for the same multi-GPU split.

Usage:
    python scripts/run_protocol_gemma_cuda.py --firm AAPL --n-repeats 20
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm_randomness.paths import EXCERPTS_DIR
from llm_randomness.manifest import write_manifest
from llm_randomness.providers.gemma_cuda import GEMMA_REPO, GEMMA_REVISION, run_config

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = EXCERPTS_DIR
RESULTS_DIR = ROOT / "results_gemma_cuda"

INSTRUCTION = (
    "Classify the overall tone of this passage from a company's 10-K filing "
    "as positive, negative, or neutral for the company. Answer with exactly "
    "one word: positive, negative, or neutral."
)

GRID = [
    {"precision": "4bit", "batch_size": 1},
    {"precision": "4bit", "batch_size": 8},
    {"precision": "8bit", "batch_size": 1},
    {"precision": "bf16", "batch_size": 1},
]


def build_prompt(excerpt: str) -> str:
    return (
        "Below is an excerpt from a company's 10-K filing (Item 1 Business and "
        f"Item 1A Risk Factors).\n\n{excerpt}\n\n{INSTRUCTION}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--firm", default="AAPL", help="ticker, matches data/sec_filings/item1_and_item1a_excerpts/<firm>.txt")
    parser.add_argument("--n-repeats", type=int, default=20)
    parser.add_argument("--device", default="auto", help="device_map value, 'auto' splits across visible GPUs")
    parser.add_argument("--max-tokens", type=int, default=10)
    args = parser.parse_args()

    excerpt = (CORPUS_DIR / f"{args.firm}.txt").read_text(encoding="utf-8")
    prompt = build_prompt(excerpt)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows, failed = [], []
    for cfg in GRID:
        print(f"--- precision={cfg['precision']} batch_size={cfg['batch_size']} ---")
        try:
            row = run_config(prompt, args.max_tokens, cfg["precision"], args.device,
                              cfg["batch_size"], args.n_repeats)
        except Exception as e:   # e.g. CUDA OOM: 8bit/bf16 may not fit on smaller GPUs
            print(f"  FAILED: {type(e).__name__}: {str(e)[:300]}")
            failed.append({**cfg, "device": args.device, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
            continue
        print(f"  internally_deterministic={row['internally_deterministic']} "
              f"distinct={row['distinct_outputs']}")
        rows.append(row)

    out_path = RESULTS_DIR / f"{args.firm}_cross_config.json"
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"\nSaved per-config results to {out_path}")

    # The point of comment #14: each config internally deterministic, but
    # configs disagree with each other.
    all_distinct_per_config = {f"{r['precision']}/bs{r['batch_size']}": set(r['distinct_outputs']) for r in rows}
    union_across_configs = set().union(*all_distinct_per_config.values())
    print(f"\nAcross {len(rows)} configs: each internally deterministic = "
          f"{all(r['internally_deterministic'] for r in rows)}; "
          f"distinct answer across configs = {len(union_across_configs)} "
          f"({union_across_configs})")

    write_manifest(
        RESULTS_DIR,
        backend="cuda",
        model_repo=GEMMA_REPO,
        model_revision=GEMMA_REVISION,
        device=args.device,
        seed=0,
        packages=["torch", "transformers", "bitsandbytes", "accelerate"],
        extra={"firm": args.firm, "n_repeats": args.n_repeats, "grid": GRID, "failed_configs": failed},
    )


if __name__ == "__main__":
    main()
