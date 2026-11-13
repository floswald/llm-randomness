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
        returns = deepseek.fetch_returns(["AAPL"], save_dir=None)
    assert returns["AAPL"] == pytest.approx(0.10)


def test_fetch_returns_skips_insufficient_history():
    def fake_ticker(symbol):
        return SimpleNamespace(history=lambda **kw: _fake_history([100.0]))  # only 1 row

    with patch.object(deepseek.yf, "Ticker", side_effect=fake_ticker):
        returns = deepseek.fetch_returns(["AAPL"], save_dir=None)
    assert "AAPL" not in returns


def test_fetch_returns_skips_on_exception_rather_than_raising():
    def fake_ticker(symbol):
        def _raise(**kw):
            raise RuntimeError("network down")
        return SimpleNamespace(history=_raise)

    with patch.object(deepseek.yf, "Ticker", side_effect=fake_ticker):
        returns = deepseek.fetch_returns(["AAPL"], save_dir=None)
    assert "AAPL" not in returns


def test_fetch_returns_multiple_tickers():
    closes = {"AAPL": [100.0, 105.0], "BA": [200.0, 190.0]}

    def fake_ticker(symbol):
        return SimpleNamespace(history=lambda **kw: _fake_history(closes[symbol]))

    with patch.object(deepseek.yf, "Ticker", side_effect=fake_ticker):
        returns = deepseek.fetch_returns(["AAPL", "BA"], save_dir=None)
    assert returns["AAPL"] == pytest.approx(0.05)
    assert returns["BA"] == pytest.approx(-0.05)


def test_fetch_returns_saves_raw_and_annual_csv(tmp_path):
    closes = {"AAPL": [100.0, 105.0], "BA": [200.0, 190.0]}

    def fake_ticker(symbol):
        return SimpleNamespace(history=lambda **kw: _fake_history(closes[symbol]))

    with patch.object(deepseek.yf, "Ticker", side_effect=fake_ticker):
        deepseek.fetch_returns(["AAPL", "BA"], save_dir=tmp_path)

    raw = pd.read_csv(tmp_path / "yahoo_prices_raw.csv")
    assert list(raw["ticker"]) == ["AAPL", "AAPL", "BA", "BA"]
    assert list(raw["Close"]) == [100.0, 105.0, 200.0, 190.0]

    annual = pd.read_csv(tmp_path / "yahoo_returns_annual.csv", index_col="ticker")["return"]
    assert annual["AAPL"] == pytest.approx(0.05)
    assert annual["BA"] == pytest.approx(-0.05)


def test_fetch_returns_default_save_dir_tracks_reassigned_results_dir(tmp_path, monkeypatch):
    """The default save_dir must re-read RESULTS_DIR at call time, not bind to whatever
    object RESULTS_DIR pointed to when fetch_returns was defined -- a plain
    `save_dir: Path | None = RESULTS_DIR` default would silently keep writing to the
    module's original results_* directory even after a caller (e.g. run_protocol_*.py's
    --results-dir) reassigns ds.RESULTS_DIR, which is exactly the "wrong directory"
    failure #31 fixed for combine_results/run_regressions/plot_tstat_distributions."""
    new_dir = tmp_path / "some_other_results_dir"
    monkeypatch.setattr(deepseek, "RESULTS_DIR", new_dir)

    def fake_ticker(symbol):
        return SimpleNamespace(history=lambda **kw: _fake_history([100.0, 110.0]))

    with patch.object(deepseek.yf, "Ticker", side_effect=fake_ticker):
        deepseek.fetch_returns(["AAPL"])  # no explicit save_dir -- must use the reassigned one

    assert (new_dir / "yahoo_returns_annual.csv").exists()
