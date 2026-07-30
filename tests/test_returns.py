"""fetch_returns is byte-identical across all three providers -- tested once against
deepseek's copy. Mocks yf.Ticker so no network call is made.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from llm_randomness.providers import deepseek


def _fake_history(closes):
    return pd.DataFrame({"Close": closes})


def test_fetch_returns_computes_simple_return():
    def fake_ticker(symbol):
        assert symbol == "AAPL"
        return SimpleNamespace(history=lambda **kw: _fake_history([100.0, 110.0]))

    with patch.object(deepseek.yf, "Ticker", side_effect=fake_ticker):
        returns = deepseek.fetch_returns(["AAPL"])
    assert returns["AAPL"] == pytest.approx(0.10)


def test_fetch_returns_skips_insufficient_history():
    def fake_ticker(symbol):
        return SimpleNamespace(history=lambda **kw: _fake_history([100.0]))  # only 1 row

    with patch.object(deepseek.yf, "Ticker", side_effect=fake_ticker):
        returns = deepseek.fetch_returns(["AAPL"])
    assert "AAPL" not in returns


def test_fetch_returns_skips_on_exception_rather_than_raising():
    def fake_ticker(symbol):
        def _raise(**kw):
            raise RuntimeError("network down")
        return SimpleNamespace(history=_raise)

    with patch.object(deepseek.yf, "Ticker", side_effect=fake_ticker):
        returns = deepseek.fetch_returns(["AAPL"])
    assert "AAPL" not in returns


def test_fetch_returns_multiple_tickers():
    closes = {"AAPL": [100.0, 105.0], "BA": [200.0, 190.0]}

    def fake_ticker(symbol):
        return SimpleNamespace(history=lambda **kw: _fake_history(closes[symbol]))

    with patch.object(deepseek.yf, "Ticker", side_effect=fake_ticker):
        returns = deepseek.fetch_returns(["AAPL", "BA"])
    assert returns["AAPL"] == pytest.approx(0.05)
    assert returns["BA"] == pytest.approx(-0.05)
