#!/usr/bin/env python3
"""Figure for slides.tex's "Source 3: floating point rounding" frame.

A toy floating-point grid (4-bit mantissa, so the tick marks are visible) over
four octaves [1,16) -- the actual mechanism behind the slide's claim: within
each octave [2^e, 2^(e+1)) representable numbers are evenly spaced, but each
octave doubles in width while keeping the same tick *count*, so the grid
visibly coarsens left to right. Real IEEE-754 doubles do exactly this with a
52-bit mantissa instead of 4 -- too fine to draw a tick comb for, which is
why this uses a toy mantissa; see the slide's own numbers (spacing ~2e-16
near 1, 16384 near 1e20) for the real magnitudes.

Usage:
    python scripts/float_grid_figure.py
        -> saves figures/float_grid.pdf (and .png for quick preview)
"""
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT_BASE = ROOT / "figures" / "float_grid"

SCIBLUE = "#005493"
GOLDDARK = "#a06400"
INKGREY = "#3c4048"
SURFACE = "#fcfcfb"

MANTISSA_BITS = 4
OCTAVES = range(0, 4)   # [1,2) [2,4) [4,8) [8,16)


def toy_float_grid(mantissa_bits: int, octaves: range) -> list:
    """All toy floats 2^e * (1 + k/2^mantissa_bits) for k in
    [0, 2^mantissa_bits) and e in `octaves`, plus the final right edge."""
    n = 2 ** mantissa_bits
    values = [2 ** e * (1 + k / n) for e in octaves for k in range(n)]
    values.append(2 ** (octaves.stop))
    return values


def main():
    values = toy_float_grid(MANTISSA_BITS, OCTAVES)

    fig, ax = plt.subplots(figsize=(11, 1.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    ax.vlines(values, 0, 1, color=SCIBLUE, linewidth=1.1)
    for e in list(OCTAVES) + [OCTAVES.stop]:
        ax.axvline(2 ** e, color=GOLDDARK, linewidth=1.3, linestyle="--", alpha=0.8)

    ax.set_xlim(2 ** OCTAVES.start, 2 ** OCTAVES.stop)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=INKGREY, labelsize=10)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(INKGREY)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        out_path = OUT_BASE.with_suffix(f".{ext}")
        plt.savefig(out_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
        print(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
