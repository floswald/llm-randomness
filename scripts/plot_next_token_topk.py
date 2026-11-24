#!/usr/bin/env python3
"""Plot the top-10 next-token probabilities of Gemma 2 and Gemma 4 from
data/next_token_topk.csv (written by scripts/next_token_topk.py), one standalone PDF per
model. The arXiv appendix shows both side by side; the slides use either.

Offline, any machine.

Usage:
    python scripts/plot_next_token_topk.py
        -> figures/next_token_topk_gemma2.pdf, figures/next_token_topk_gemma4.pdf
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_randomness.providers.gemma_variants import plot_single_topk  # noqa: E402

IN_PATH = ROOT / "data" / "next_token_topk.csv"
LABELS = {"gemma2": "gemma-2-2b-it", "gemma4": "gemma-4-26b-a4b-it"}
# 16:9, sized so labels read at about 7 pt when the paper sets two side by side
FIGSIZE = (5.6, 3.15)
FONTSIZE = 12


def main():
    df = pd.read_csv(IN_PATH, keep_default_na=False)   # a token may read "nan" or "null"
    for model, sub in df.sort_values("rank").groupby("model"):
        topk = list(zip(sub["token"], sub["token_id"], sub["prob"]))
        out = plot_single_topk(topk, model_name=LABELS.get(model, model),
                               out_path=ROOT / "figures" / f"next_token_topk_{model}.pdf",
                               figsize=FIGSIZE, fontsize=FONTSIZE)
        print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
