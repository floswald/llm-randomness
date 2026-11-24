#!/usr/bin/env python3
"""Sampled sentence continuations of Gemma-2-2B, run locally via MLX.

Reproduces the book's Figure 7.5 -> 7.6 pipeline: take the top-k next tokens
after a sentence stem (Figure 7.5/next_token_topk_gemma2.pdf), force each
continuation to start with one of them, then sample the rest -- so the first
word of each printed/plotted line lines up with a bar in
next_token_topk_gemma2.pdf. E.g. "The reliability of Wikipedia is
very" fanning out into "...much...", "...important...", "...often...",
matching that figure's top-10 instruction-tuned bars in order.

    python scripts/sentence_variants.py
        -> seeds N continuations from the stem's own top-N next tokens, prints each
           and saves them to data/sentence_variants.csv, from which
           scripts/plot_sentence_variants.py draws figures/gemma_sentence_variants.pdf
           offline.

    python scripts/sentence_variants.py "The reliability of Wikipedia is very" \\
        --n 10 --temperature 0.8 --frequency-penalty 2.0 --max-tokens 50
        -> same, with explicit stem/sample count/temperature/penalty/length
           (these are the defaults -- see the gemma_variants module docstring
           for why temperature is 0.8).

    python scripts/sentence_variants.py "..." --free-sample
        -> old behaviour: every continuation sampled from scratch (first word
           not forced to a specific top-k token, so repeats are possible).

    python scripts/sentence_variants.py "..." --no-save
        -> prints only, saves nothing.

Apple Silicon only -- MLX is Mac-only. Requires mlx, mlx-lm, huggingface_hub.
Downloads the pinned mlx-community/gemma-2-2b-it-4bit weights on first run
(~1.5GB) -- much smaller than the paper's Gemma-4 checkpoint.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_randomness.providers import gemma_variants as gv  # noqa: E402

OUT_PATH = ROOT / "data" / "sentence_variants.csv"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="*",
                   help=f"sentence stem to sample from (default: {gv.DEFAULT_TEXT!r})")
    p.add_argument("--model", default=gv.GEMMA2_REPO, help="MLX model repo id")
    p.add_argument("--revision", default=gv.GEMMA2_REVISION,
                   help="pinned revision of --model; pass 'none' to take whatever HEAD is")
    p.add_argument("--n", type=int, default=gv.DEFAULT_N, help="number of continuations")
    p.add_argument("--temperature", type=float, default=gv.DEFAULT_TEMPERATURE)
    p.add_argument("--max-tokens", type=int, default=gv.DEFAULT_MAX_TOKENS,
                   help="max tokens generated per continuation (forced first token included)")
    p.add_argument("--frequency-penalty", type=float, default=gv.DEFAULT_FREQUENCY_PENALTY,
                   help="penalizes repeated tokens within a continuation")
    p.add_argument("--seed", type=int, default=gv.DEFAULT_SEED,
                   help="base RNG seed (varied per continuation) for reproducible sampling; "
                        "ignored with --free-sample")
    p.add_argument("--free-sample", action="store_true",
                   help="sample every continuation from scratch instead of forcing its first "
                        "token to one of the stem's own top-k next tokens (default: forced, "
                        "to match next_token_topk_gemma2.pdf's bars one-for-one)")
    p.add_argument("--no-save", action="store_true", help="print only, save nothing")
    p.add_argument("--out", default=str(OUT_PATH), help="CSV output path")
    return p.parse_args()


def main():
    args = parse_args()

    text = " ".join(args.text) if args.text else gv.DEFAULT_TEXT
    revision = None if args.revision.lower() in ("none", "") else args.revision

    model, tokenizer = gv.load_gemma2(args.model, revision)

    if args.free_sample:
        continuations = gv.sample_continuations(model, tokenizer, text, args.n,
                                                 args.max_tokens, args.temperature,
                                                 args.frequency_penalty)
    else:
        topk = gv.next_token_topk(model, tokenizer, text, k=args.n)
        continuations = gv.sample_continuations_seeded(model, tokenizer, text, topk,
                                                        args.max_tokens, args.temperature,
                                                        args.frequency_penalty, args.seed)

    print(gv.format_variants(text, continuations, args.temperature))

    if not args.no_save:
        pd.DataFrame({
            "model": args.model, "revision": revision or "", "stem": text,
            "temperature": args.temperature, "frequency_penalty": args.frequency_penalty,
            "seed": "" if args.free_sample else args.seed,
            "rank": range(1, len(continuations) + 1), "continuation": continuations,
        }).to_csv(args.out, index=False)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
