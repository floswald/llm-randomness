#!/usr/bin/env python3
"""Download the calendar-2025 Yahoo Finance prices of the corpus firms, overwriting
data/yahoo_prices_raw.csv and data/yahoo_returns_annual.csv.

Every other script reads these two files and makes no network call when they exist;
this one always downloads. Yahoo may revise adjusted prices, so a new download can
differ slightly from the shipped files.

Usage:
    python scripts/download_returns.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llm_randomness import returns as R  # noqa: E402
from llm_randomness.paths import EXCERPTS_DIR  # noqa: E402


def main():
    tickers = sorted(p.stem for p in EXCERPTS_DIR.glob("*.txt"))
    if not tickers:
        raise SystemExit(f"no excerpts in {EXCERPTS_DIR}; run `make prepare` first")
    print(f"downloading {R.RETURN_PERIOD} prices for {len(tickers)} firms from Yahoo Finance")
    returns, raw_df = R.download_returns(tickers)
    if not len(returns):
        raise SystemExit("no prices downloaded; the shipped files are left unchanged")
    R.DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(R.DATA_DIR / R.PRICES_FILE)
    returns.rename_axis("ticker").to_csv(R.DATA_DIR / R.RETURNS_FILE)
    print(f"{len(returns)} returns -> {R.DATA_DIR / R.RETURNS_FILE}")


if __name__ == "__main__":
    main()
