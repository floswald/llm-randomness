import pandas as pd

from llm_randomness.papers.fetch import (
    abstract_from_inverted,
    build_matchers,
    concept_pattern,
    flag_matches,
    flex_pattern,
)


def test_flex_pattern_matches_hyphen_space_and_bare_variants():
    pat = flex_pattern("GPT-4")
    assert pat.search("we used GPT-4 for this task")
    assert pat.search("we used GPT 4 for this task")
    assert pat.search("we used GPT4 for this task")


def test_flex_pattern_does_not_match_longer_suffixed_name():
    pat = flex_pattern("GPT-4")
    assert not pat.search("we used GPT-4o for this task")


def test_flex_pattern_bounded_by_word_boundary():
    pat = flex_pattern("Qwen2.5")
    assert pat.search("Qwen 2.5 was released")
    assert not pat.search("Qwen2.5-Max improved on this")


def test_concept_pattern_matches_plural_and_hyphenated_forms():
    pat = concept_pattern("LLM")
    assert pat.search("this LLM performs well")
    assert pat.search("these LLMs perform well")
    assert pat.search("an LLM-based approach")


def test_concept_pattern_multi_word_umbrella_term():
    pat = concept_pattern("generative AI")
    assert pat.search("use of generative AI in research")
    assert pat.search("use of generative-AI in research")
    assert pat.search("uses of generative AIs")


def test_build_matchers_covers_models_and_concepts():
    matchers = build_matchers()
    queries = {q for q, _prov, _pat in matchers}
    assert "GPT-4" in queries
    assert "LLM" in queries  # a concept, not a model


def test_flag_matches_pre_release_flag():
    df = pd.DataFrame([
        {"model": "GPT-4", "provider": "OpenAI", "year": 2021, "title": "uses GPT-4", "abstract": ""},
    ])
    flagged = flag_matches(df)
    assert bool(flagged.loc[0, "pre_release"]) is True  # GPT-4 released 2023, paper is 2021


def test_flag_matches_stale_match_when_pattern_no_longer_fires():
    df = pd.DataFrame([
        {"model": "GPT-4", "provider": "OpenAI", "year": 2023, "title": "no mention here", "abstract": "none either"},
    ])
    flagged = flag_matches(df)
    assert bool(flagged.loc[0, "stale_match"]) is True


def test_flag_matches_ambiguous_watchlist():
    df = pd.DataFrame([
        {"model": "LLM", "provider": "(concept)", "year": 2023, "title": "an LL.M. degree", "abstract": ""},
    ])
    flagged = flag_matches(df)
    assert bool(flagged.loc[0, "ambiguous"]) is True


def test_flag_matches_clean_row_has_no_flags():
    df = pd.DataFrame([
        {"model": "GPT-4", "provider": "OpenAI", "year": 2024, "title": "we evaluate GPT-4 on this task", "abstract": ""},
    ])
    flagged = flag_matches(df)
    assert flagged.loc[0, "flag"] == ""


def test_abstract_from_inverted_reconstructs_word_order():
    inv = {"large": [1], "language": [2], "a": [0], "model": [3]}
    assert abstract_from_inverted(inv) == "a large language model"


def test_abstract_from_inverted_empty_input():
    assert abstract_from_inverted(None) == ""
    assert abstract_from_inverted({}) == ""
