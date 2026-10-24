#!/usr/bin/env python3
"""Instruction-tuned-only next-token distribution -- Gemma-2-2B-it, MLX.

Single-panel, 16:9 version of the right panel of instruction_tuning_figure.py:
top-10 next-token probabilities after "The reliability of Wikipedia is very"
for the instruction-tuned checkpoint (mlx-community/gemma-2-2b-it-4bit).

    python scripts/it_topk_figure.py
        -> saves figures/gemma2_it_topk_169.png

Apple Silicon only -- MLX is Mac-only. Requires mlx, mlx-lm, huggingface_hub.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_randomness.providers import gemma_variants as gv


def main():
    text = gv.DEFAULT_TEXT

    it_model, it_tok = gv.load_gemma2(gv.GEMMA2_REPO, gv.GEMMA2_REVISION)
    it_topk = gv.next_token_topk(it_model, it_tok, text, k=10)
    del it_model

    print(f"{text!r} top-10 next tokens (instruction-tuned):\n")
    for tok, _id, p in it_topk:
        print(f"    {tok!r:<16} {p:.4f}")

    out_path = gv.plot_single_topk(it_topk)
    print(f"\nSaved figure to {out_path}")


if __name__ == "__main__":
    main()
