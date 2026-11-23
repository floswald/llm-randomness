"""fetch_returns lives in llm_randomness.returns and is shared by all providers.
Mocks yf.Ticker so no network call is made.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from llm_randomness import returns as R
from llm_randomness.providers import deepseek, gemma


def _fake_history(closes):
    return pd.DataFrame({"Close": closes})


def _ticker_from(closes):
    def fake_ticker(symbol):
        return SimpleNamespace(history=lambda **kw: _fake_history(closes[symbol]))
    return fake_ticker


def test_providers_share_one_fetch_returns():
    assert deepseek.fetch_returns is R.fetch_returns
    assert gemma.fetch_returns is R.fetch_returns


def test_fetch_returns_computes_simple_return():
    with patch.object(R.yf, "Ticker", side_effect=_ticker_from({"AAPL": [100.0, 110.0]})):
        returns = R.fetch_returns(["AAPL"], data_dir=None)
    assert returns["AAPL"] == pytest.approx(0.10)


def test_fetch_returns_skips_insufficient_history():
    with patch.object(R.yf, "Ticker", side_effect=_ticker_from({"AAPL": [100.0]})):  # only 1 row
        returns = R.fetch_returns(["AAPL"], data_dir=None)
    assert "AAPL" not in returns


def test_fetch_returns_skips_on_exception_rather_than_raising():
    def fake_ticker(symbol):
        def _raise(**kw):
            raise RuntimeError("network down")
        return SimpleNamespace(history=_raise)

    with patch.object(R.yf, "Ticker", side_effect=fake_ticker):
        returns = R.fetch_returns(["AAPL"], data_dir=None)
    assert "AAPL" not in returns


def test_fetch_returns_multiple_tickers():
    closes = {"AAPL": [100.0, 105.0], "BA": [200.0, 190.0]}
    with patch.object(R.yf, "Ticker", side_effect=_ticker_from(closes)):
        returns = R.fetch_returns(["AAPL", "BA"], data_dir=None)
    assert returns["AAPL"] == pytest.approx(0.05)
    assert returns["BA"] == pytest.approx(-0.05)


def test_fetch_returns_saves_raw_and_annual_csv(tmp_path):
    closes = {"AAPL": [100.0, 105.0], "BA": [200.0, 190.0]}
    with patch.object(R.yf, "Ticker", side_effect=_ticker_from(closes)):
        R.fetch_returns(["AAPL", "BA"], data_dir=tmp_path)

    raw = pd.read_csv(tmp_path / R.PRICES_FILE)
    assert list(raw["ticker"]) == ["AAPL", "AAPL", "BA", "BA"]
    assert list(raw["Close"]) == [100.0, 105.0, 200.0, 190.0]

    annual = pd.read_csv(tmp_path / R.RETURNS_FILE, index_col="ticker")["return"]
    assert annual["AAPL"] == pytest.approx(0.05)
    assert annual["BA"] == pytest.approx(-0.05)


def test_fetch_returns_uses_existing_files_without_downloading(tmp_path):
    (tmp_path / R.PRICES_FILE).write_text("Date,ticker,Close\n")
    (tmp_path / R.RETURNS_FILE).write_text("ticker,return\nAAPL,0.12\nBA,-0.03\n")

    with patch.object(R.yf, "Ticker", side_effect=AssertionError("must not download")):
        returns = R.fetch_returns(["BA", "AAPL", "EA"], data_dir=tmp_path)

    assert list(returns.index) == ["BA", "AAPL"]          # EA has no data, left out
    assert returns["AAPL"] == pytest.approx(0.12)
    assert (tmp_path / R.RETURNS_FILE).read_text() == "ticker,return\nAAPL,0.12\nBA,-0.03\n"


def test_shipped_yahoo_files_are_used_by_default():
    # data/yahoo_*.csv ship with the repository, so the default never hits the network.
    with patch.object(R.yf, "Ticker", side_effect=AssertionError("must not download")):
        returns = R.fetch_returns(["AAPL", "EA"])
    assert list(returns.index) == ["AAPL"]
