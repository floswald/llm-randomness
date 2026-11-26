#!/usr/bin/env python3
"""Top-10 next-token probabilities after one sentence stem, for Gemma 2 and Gemma 4.

Illustrates Section 3.1 of the paper (deliberate sampling) with real numbers: the
probability distribution a model draws the next token from. Gemma 2 (2B,
mlx-community/gemma-2-2b-it-4bit) continues the stem as raw text. Gemma 4 (the paper's
26B-A4B checkpoint) is a chat model, so the stem is pre-filled as the start of its reply
to "Continue this sentence." -- see gemma_variants.gemma4_next_token_topk.

No sampling is involved: the probabilities come from one forward pass, so they repeat
on a given machine. Different hardware can shift them in the last digits.

Writes data/next_token_topk.csv; scripts/plot_next_token_topk.py draws the figures from
it, offline.

Apple Silicon only (MLX). Loads both models in turn, about 18 GB of weights.

Usage:
    python scripts/next_token_topk.py
"""
import gc
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_randomness.models import MODELS  # noqa: E402
from llm_randomness.providers import gemma_variants as gv  # noqa: E402
from llm_randomness.providers.gemma import GEMMA_REPO  # noqa: E402

OUT_PATH = ROOT / "data" / "next_token_topk.csv"
K = 10


def rows(model_key: str, repo: str, prompt: str, topk: list) -> list:
    return [{"model": model_key, "repo": repo, "revision": MODELS[repo], "stem": gv.DEFAULT_TEXT,
             "prompt": prompt, "rank": rank, "token": token, "token_id": token_id, "prob": prob}
            for rank, (token, token_id, prob) in enumerate(topk, start=1)]


def free_gpu_memory():
    """Call after deleting a model: MLX keeps freed GPU buffers in its cache until
    cleared, so Gemma 2's memory would otherwise stay held while Gemma 4 loads."""
    import mlx.core as mx

    gc.collect()
    mx.clear_cache()


def main():
    out = []

    model, tokenizer = gv.load_gemma2()
    out += rows("gemma2", gv.GEMMA2_REPO, "raw continuation",
                gv.next_token_topk(model, tokenizer, gv.DEFAULT_TEXT, k=K))
    del model, tokenizer
    free_gpu_memory()

    model, processor = gv.load_gemma4()
    out += rows("gemma4", GEMMA_REPO, f"reply to {gv.GEMMA4_INSTRUCTION!r}",
                gv.gemma4_next_token_topk(model, processor, gv.DEFAULT_TEXT, k=K))

    df = pd.DataFrame(out)
    df.to_csv(OUT_PATH, index=False)
    print(df[["model", "rank", "token", "prob"]].to_string(index=False))
    print(f"\nSaved {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
