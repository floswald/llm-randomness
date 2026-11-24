#!/usr/bin/env python3
"""Plot the sampled Gemma 2 sentence continuations in data/sentence_variants.csv
(written by scripts/sentence_variants.py): the stem once, then one continuation per
row, each starting with one of the stem's top next tokens.

Offline, any machine.

Usage:
    python scripts/plot_sentence_variants.py
        -> figures/gemma_sentence_variants.pdf
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_randomness.providers import gemma_variants as gv  # noqa: E402

IN_PATH = ROOT / "data" / "sentence_variants.csv"


def main():
    df = pd.read_csv(IN_PATH, keep_default_na=False).sort_values("rank")
    out = gv.plot_variants(df["stem"].iloc[0], df["continuation"].tolist(),
                           float(df["temperature"].iloc[0]), gv.DEFAULT_FIG_PATH)
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
