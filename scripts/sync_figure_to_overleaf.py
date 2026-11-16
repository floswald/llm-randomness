#!/usr/bin/env python3
"""Copy one figure from figures/ into overleaf/MS_submission/figures/ under a
new name, so the change shows up as a visible one-line \\includegraphics diff
in the tex rather than a silent binary swap under an unchanged filename.

Never pushes anything -- that stays a deliberate, reviewed `olcli` step.

Usage:
    python scripts/sync_figure_to_overleaf.py <src-in-figures/> <dest-base-name>

Example:
    python scripts/sync_figure_to_overleaf.py \\
        figures/deepseek_v4_pro_tstat_distribution_dualaxis_reconstruction.pdf \\
        deepseek_v4_pro_tstat_distribution_new_palette

Writes overleaf/MS_submission/figures/deepseek_v4_pro_tstat_distribution_new_palette.pdf
and prints the \\includegraphics line to put in the tex.
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "figures"
OVERLEAF_FIGURES_DIR = ROOT / "overleaf" / "MS_submission" / "figures"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", help="source file, relative to figures/ or an absolute/relative path into it")
    p.add_argument("dest_base", help="destination base name (no extension) under overleaf/MS_submission/figures/")
    args = p.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = (FIGURES_DIR / src.name) if src.parent == Path(".") else (ROOT / src)
    if not src.exists():
        sys.exit(f"source not found: {src}")

    dest = OVERLEAF_FIGURES_DIR / f"{args.dest_base}{src.suffix}"
    OVERLEAF_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)

    print(f"Copied {src.relative_to(ROOT)} -> {dest.relative_to(ROOT)}")
    print(f"Now point the relevant \\includegraphics at: figures/{dest.name}")
    print("Nothing was pushed to Overleaf -- review with `olcli diff`, then push yourself when ready.")


if __name__ == "__main__":
    main()
