"""regress_one / regress_one_run differ in signature and guard conditions across the
3 providers -- pinned here rather than unified. All three run a single-regressor OLS
(return ~ const + tone) and require >= 3 firms after the inner join; gemma additionally
requires the tone regressor to have at least 2 distinct values (zero-variance guard).
"""
import pandas as pd
import pytest

from llm_randomness.providers import anthropic as claude
from llm_randomness.providers import deepseek, gemma, openai_gpt


def _returns(values):
    return pd.Series(values, name="return")


def test_deepseek_regress_one_below_min_firms_returns_none():
    df = pd.DataFrame([
        {"firm": "AAPL", "temperature": "default", "run": 0, "tone": 1},
        {"firm": "BA", "temperature": "default", "run": 0, "tone": -1},
    ])
    returns = _returns({"AAPL": 0.1, "BA": -0.05})
    assert deepseek.regress_one(df, returns, None, 0) is None  # only 2 firms, need >= 3


def test_deepseek_regress_one_valid_regression():
    df = pd.DataFrame([
        {"firm": f, "temperature": "default", "run": 0, "tone": t}
        for f, t in zip(["AAPL", "BA", "CAT", "DIS"], [1, -1, 0, 1])
    ])
    returns = _returns({"AAPL": 0.2, "BA": -0.1, "CAT": 0.0, "DIS": 0.15})
    result = deepseek.regress_one(df, returns, None, 0)
    assert result is not None
    assert result["temperature"] == "default"
    assert result["n"] == 4
    assert "t" in result and "p" in result


def test_deepseek_regress_one_filters_by_temperature_and_run():
    df = pd.DataFrame([
        {"firm": "AAPL", "temperature": "default", "run": 0, "tone": 1},
        {"firm": "BA", "temperature": "default", "run": 0, "tone": -1},
        {"firm": "CAT", "temperature": "default", "run": 0, "tone": 0},
        {"firm": "AAPL", "temperature": "0.0", "run": 0, "tone": 1},  # wrong condition
        {"firm": "BA", "temperature": "0.0", "run": 0, "tone": -1},
        {"firm": "CAT", "temperature": "0.0", "run": 0, "tone": 0},
        {"firm": "AAPL", "temperature": "default", "run": 1, "tone": 1},  # wrong run
    ])
    returns = _returns({"AAPL": 0.2, "BA": -0.1, "CAT": 0.0})
    result = deepseek.regress_one(df, returns, None, 0)
    assert result["n"] == 3  # only the (default, run=0) rows


def test_openai_regress_one_run_below_min_firms_returns_none():
    df = pd.DataFrame([{"firm": "AAPL", "run": 0, "tone": 1}])
    returns = _returns({"AAPL": 0.1})
    assert openai_gpt.regress_one_run(df, returns, 0) is None


def test_openai_regress_one_run_valid_regression():
    df = pd.DataFrame([
        {"firm": f, "run": 0, "tone": t}
        for f, t in zip(["AAPL", "BA", "CAT"], [1, -1, 0])
    ])
    returns = _returns({"AAPL": 0.2, "BA": -0.1, "CAT": 0.0})
    result = openai_gpt.regress_one_run(df, returns, 0)
    assert result is not None
    assert result["n"] == 3
    assert "temperature" not in result  # openai has no temperature axis


def test_gemma_regress_one_run_below_min_firms_returns_none():
    df = pd.DataFrame([{"firm": "AAPL", "temperature": 0.0, "run": 0, "tone": 1}])
    returns = _returns({"AAPL": 0.1})
    assert gemma.regress_one_run(df, returns, 0.0, 0) is None


def test_gemma_regress_one_run_zero_variance_tone_returns_none():
    """The extra guard not present in deepseek/openai_gpt: >= 3 firms is not enough if
    every firm's tone is identical -- OLS on a constant regressor is degenerate."""
    df = pd.DataFrame([
        {"firm": f, "temperature": 0.0, "run": 0, "tone": 0}  # all neutral, zero variance
        for f in ["AAPL", "BA", "CAT", "DIS"]
    ])
    returns = _returns({"AAPL": 0.2, "BA": -0.1, "CAT": 0.0, "DIS": 0.1})
    assert gemma.regress_one_run(df, returns, 0.0, 0) is None


def test_gemma_regress_one_run_valid_regression():
    df = pd.DataFrame([
        {"firm": f, "temperature": 0.0, "run": 0, "tone": t}
        for f, t in zip(["AAPL", "BA", "CAT", "DIS"], [1, -1, 0, 1])
    ])
    returns = _returns({"AAPL": 0.2, "BA": -0.1, "CAT": 0.0, "DIS": 0.15})
    result = gemma.regress_one_run(df, returns, 0.0, 0)
    assert result is not None
    assert result["temperature"] == 0.0
    assert result["n"] == 4


def test_anthropic_regress_one_run_below_min_firms_returns_none():
    df = pd.DataFrame([{"firm": "AAPL", "run": 0, "tone": 1}])
    returns = _returns({"AAPL": 0.1})
    assert claude.regress_one_run(df, returns, 0) is None


def test_anthropic_regress_one_run_valid_regression():
    df = pd.DataFrame([
        {"firm": f, "run": 0, "tone": t}
        for f, t in zip(["AAPL", "BA", "CAT"], [1, -1, 0])
    ])
    returns = _returns({"AAPL": 0.2, "BA": -0.1, "CAT": 0.0})
    result = claude.regress_one_run(df, returns, 0)
    assert result is not None
    assert result["n"] == 3
    assert "temperature" not in result  # no temperature axis, mirroring openai_gpt
