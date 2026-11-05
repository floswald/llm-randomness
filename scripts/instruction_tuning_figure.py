#!/usr/bin/env python3
"""Base vs. instruction-tuned next-token distributions -- Gemma-2-2B, MLX.

Reproduces the book's Figure 7.7: side-by-side top-10 next-token
probabilities after "The reliability of Wikipedia is very", for the base
(mlx-community/gemma-2-2b-4bit) and instruction-tuned
(mlx-community/gemma-2-2b-it-4bit) checkpoints -- showing how instruction
tuning sharpens the distribution (compare the top-1 probability in each
panel).

    python scripts/instruction_tuning_figure.py
        -> saves figures/gemma2_instruction_tuning_topk.png

Apple Silicon only -- MLX is Mac-only. Requires mlx, mlx-lm, huggingface_hub.
Downloads both pinned ~1.5GB checkpoints on first run.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_randomness.providers import gemma_variants as gv


def main():
    text = gv.DEFAULT_TEXT

    base_model, base_tok = gv.load_gemma2(gv.GEMMA2_BASE_REPO, gv.GEMMA2_BASE_REVISION)
    base_topk = gv.next_token_topk(base_model, base_tok, text, k=10)
    del base_model

    it_model, it_tok = gv.load_gemma2(gv.GEMMA2_REPO, gv.GEMMA2_REVISION)
    it_topk = gv.next_token_topk(it_model, it_tok, text, k=10)
    del it_model

    print(f"{text!r} top-10 next tokens:\n")
    print("  base (gemma-2-2b):")
    for tok, _id, p in base_topk:
        print(f"    {tok!r:<16} {p:.4f}")
    print("  instruction-tuned (gemma-2-2b-it):")
    for tok, _id, p in it_topk:
        print(f"    {tok!r:<16} {p:.4f}")

    out_path = gv.plot_tuning_comparison(base_topk, it_topk)
    print(f"\nSaved figure to {out_path}")


if __name__ == "__main__":
    main()
