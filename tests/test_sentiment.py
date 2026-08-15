"""digitize_sentiment differs by provider -- deepseek and gemma default every
unparseable output to neutral (0, never dropped); openai_gpt returns None
(dropped via dropna in the regression step). This is a genuine difference between
the shipped notebooks, not an oversight -- pinned here so unification (if it
happens) can't silently collapse the two behaviors into one.
"""
import pytest

from llm_randomness.providers import anthropic as claude
from llm_randomness.providers import deepseek, gemma, openai_gpt


@pytest.mark.parametrize("mod", [deepseek, gemma])
def test_neutral_default_providers_exact_match(mod):
    assert mod.digitize_sentiment("positive") == 1
    assert mod.digitize_sentiment("negative") == -1
    assert mod.digitize_sentiment("neutral") == 0


@pytest.mark.parametrize("mod", [deepseek, gemma])
def test_neutral_default_providers_case_and_whitespace_insensitive(mod):
    assert mod.digitize_sentiment("  Positive\n") == 1


@pytest.mark.parametrize("mod", [deepseek, gemma])
def test_neutral_default_providers_keyword_fallback(mod):
    assert mod.digitize_sentiment("the tone is positive overall") == 1


@pytest.mark.parametrize("mod", [deepseek, gemma])
def test_neutral_default_providers_alias_neither_maps_to_neutral(mod):
    assert mod.digitize_sentiment("neither") == 0


@pytest.mark.parametrize("mod", [deepseek, gemma])
def test_neutral_default_providers_fuzzy_typo_match(mod):
    assert mod.digitize_sentiment("neural") == 0  # 0.923 similarity to "neutral", cutoff 0.8


@pytest.mark.parametrize("mod", [deepseek, gemma])
def test_neutral_default_providers_unparseable_defaults_to_neutral(mod):
    assert mod.digitize_sentiment("REFUSED") == 0
    assert mod.digitize_sentiment("__RETRY__ some error") == 0
    assert mod.digitize_sentiment("completely unrelated text") == 0


@pytest.mark.parametrize("mod", [openai_gpt, claude])
def test_none_returning_providers_exact_match(mod):
    assert mod.digitize_sentiment("positive") == 1
    assert mod.digitize_sentiment("negative") == -1
    assert mod.digitize_sentiment("neutral") == 0


@pytest.mark.parametrize("mod", [openai_gpt, claude])
def test_none_returning_providers_keyword_fallback(mod):
    assert mod.digitize_sentiment("the tone is positive overall") == 1


@pytest.mark.parametrize("mod", [openai_gpt, claude])
def test_none_returning_providers_unparseable_returns_none_not_neutral(mod):
    """The key divergence from deepseek/gemma: no alias table, no fuzzy matching,
    and unparseable output returns None (dropped via dropna) rather than defaulting
    to neutral. anthropic.py deliberately mirrors openai_gpt.py's shape here."""
    assert mod.digitize_sentiment("REFUSED") is None
    assert mod.digitize_sentiment("__RETRY__ some error") is None
    assert mod.digitize_sentiment("neither") is None  # no SENTIMENT_ALIASES here
    assert mod.digitize_sentiment("neural") is None   # no fuzzy fallback here
