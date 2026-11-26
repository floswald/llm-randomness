"""Calendar-2025 stock returns from Yahoo Finance, shared by all sentiment providers.

The repository ships the Yahoo Finance data of the reference run in `data/`:
    yahoo_prices_raw.csv      one row per ticker-day, as returned by yfinance
    yahoo_returns_annual.csv  one row per ticker: ticker, return

If both files exist, fetch_returns reads the returns from them and makes no network call.
Otherwise it downloads the prices from Yahoo Finance and writes both files.
"""
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]       # src/llm_randomness -> repo root
DATA_DIR = ROOT / "data"
PRICES_FILE = "yahoo_prices_raw.csv"
RETURNS_FILE = "yahoo_returns_annual.csv"

RETURN_PERIOD = ("2025-01-01", "2026-01-01")  # calendar-2025 "synchronous" return


def download_returns(tickers: list) -> tuple[pd.Series, pd.DataFrame]:
    """Download daily prices from Yahoo Finance and compute each ticker's simple return
    over RETURN_PERIOD. Tickers without at least two prices are skipped."""
    start, end = RETURN_PERIOD
    rows = {}
    raw = []
    for i, ticker in enumerate(tickers, 1):
        try:
            hist = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
            if len(hist) < 2:
                print(f"  {ticker}: insufficient price data, skipping")
                continue
            raw.append(hist.assign(ticker=ticker))
            rows[ticker] = hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1
        except Exception as e:
            print(f"  {ticker}: {type(e).__name__}: {e} -- skipping")
        if i % 25 == 0:
            print(f"  fetched {i}/{len(tickers)}")
    returns = pd.Series(rows, name="return", dtype=float)
    raw_df = pd.concat(raw) if raw else pd.DataFrame()
    if raw:
        raw_df = raw_df[["ticker"] + [c for c in raw_df.columns if c != "ticker"]]
    return returns, raw_df


def fetch_returns(tickers: list, data_dir: Path | None = DATA_DIR) -> pd.Series:
    """Return each ticker's calendar-2025 return.

    If `data_dir` holds both Yahoo files, the returns come from yahoo_returns_annual.csv
    and nothing is downloaded; tickers missing from that file are left out, as a failed
    download would be. Otherwise the prices are downloaded and both files are written to
    `data_dir`. With data_dir=None, always download and write nothing."""
    tickers = list(tickers)
    if data_dir is not None:
        data_dir = Path(data_dir)
        prices_path, returns_path = data_dir / PRICES_FILE, data_dir / RETURNS_FILE
        if prices_path.exists() and returns_path.exists():
            cached = pd.read_csv(returns_path, index_col="ticker")["return"]
            missing = [t for t in tickers if t not in cached.index]
            print(f"  using Yahoo Finance returns from {returns_path} (no download)"
                  + (f"; no data for {missing}" if missing else ""))
            return cached.reindex([t for t in tickers if t in cached.index]).rename("return")

    returns, raw_df = download_returns(tickers)
    if data_dir is not None:
        data_dir.mkdir(parents=True, exist_ok=True)
        if len(raw_df):
            raw_df.to_csv(prices_path)
        returns.rename_axis("ticker").to_csv(returns_path)
        print(f"  saved Yahoo Finance prices and returns to {data_dir}")
    return returns
