#!/usr/bin/env python3
"""Make a freshly fetched data/llm_mentions.xlsx shippable: remove the abstracts.

OpenAlex does not distribute abstracts as plain text and publishers usually hold their
copyright, so the shipped workbook omits them. Before dropping the column, this removes
the matches that the false-positive filter flags as stale after re-checking the
abstract (the filter cannot re-check them once the abstract is gone). Figures 1, A1 and
A2 come out the same from the stripped workbook.

Usage (after `python scripts/run_papers.py`, before committing the workbook):
    python scripts/strip_abstracts.py
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from llm_randomness.papers import fetch as F


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("workbook", nargs="?", default=str(ROOT / "data" / "llm_mentions.xlsx"))
    wb = p.parse_args().workbook

    xl = pd.read_excel(wb, sheet_name=None, dtype={"value": str})
    papers = xl["papers"]
    if "abstract" not in papers.columns:
        print(f"{wb} has no abstract column -- nothing to do")
        return
    flagged = F.flag_matches(papers.drop_duplicates())
    stale = set(map(tuple, flagged.loc[flagged["stale_match"], ["openalex_id", "model"]].values))
    keep = ~papers[["openalex_id", "model"]].apply(tuple, axis=1).isin(stale)
    xl["papers"] = papers[keep].drop(columns=["abstract"])
    with pd.ExcelWriter(wb, engine="openpyxl") as xw:
        for name, df in xl.items():
            df.to_excel(xw, sheet_name=name, index=False)
    print(f"{wb}: dropped {int((~keep).sum())} stale matches and the abstract column "
          f"({len(xl['papers'])} rows left)")


if __name__ == "__main__":
    main()
