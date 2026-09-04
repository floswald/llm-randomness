"""Gemma prompt-engineering experiment -- offline unit coverage.

The generation itself needs Apple Silicon + local weights (marked `mlx`,
deselected by default). Everything here is the surrounding logic that decides
what gets run, how outputs are parsed, and how resume knows a firm is done --
a regression in any of these silently invalidates the experiment.
"""
from pathlib import Path

import pandas as pd
import pytest

from llm_randomness.providers import gemma
from llm_randomness.providers import gemma_prompteng as gpe


# --- prompts -------------------------------------------------------------

def test_p0_is_verbatim_paper_prompt():
    excerpt = "Some 10-K text."
    assert gpe.build_prompt(excerpt, "P0") == gemma.build_prompt(excerpt, "sentiment")


def test_rigid_contract_present_from_p1_on():
    for pid in ("P1", "P2", "P3"):
        assert "exactly one word, lowercase" in gpe.build_prompt("x", pid)
    assert "exactly one word, lowercase" not in gpe.build_prompt("x", "P0")


def test_rubric_present_from_p2_on():
    for pid in ("P2", "P3"):
        assert "going-concern doubt" in gpe.build_prompt("x", pid)
    for pid in ("P0", "P1"):
        assert "going-concern doubt" not in gpe.build_prompt("x", pid)


def test_p2b_is_rubric_before_excerpt_no_examples():
    p = gpe.build_prompt("TARGET", "P2b")
    assert "going-concern doubt" in p                     # has the rubric
    assert "Answer: positive" not in p                    # no few-shot
    assert p.index("going-concern doubt") < p.index("TARGET")   # rubric first


def test_p3_has_three_fewshot_answers_and_the_excerpt():
    p = gpe.build_prompt("TARGET-EXCERPT", "P3")
    assert p.count("Answer: ") == 3
    assert "Answer: positive" in p and "Answer: neutral" in p and "Answer: negative" in p
    assert "TARGET-EXCERPT" in p


# --- parse routing -----------------------------------------------------

@pytest.mark.parametrize("out,val,route", [
    ("positive", 1, "exact"),
    ("  Negative\n", -1, "exact"),
    ("neither", 0, "alias"),
    ("the tone is positive overall", 1, "substring"),
    ("neural", 0, "fuzzy"),
    ("completely unrelated", 0, "default"),
    ("REFUSED", 0, "default"),
])
def test_classify_parse_routes(out, val, route):
    assert gpe.classify_parse(out) == (val, route)


def test_digitize_matches_gemma_values():
    for s in ("positive", "negative", "neutral", "neither", "neural", "junk"):
        assert gpe.digitize_sentiment(s) == gemma.digitize_sentiment(s)


# --- scope / resumability --------------------------------------------

def test_total_per_firm_arithmetic():
    assert gpe.TOTAL_PER_FIRM == (
        len(gpe.PROMPTS) * len(gpe.QUESTIONS) * sum(gpe.RUNS_PER_TEMP.values())
    )


def test_run_in_scope_is_per_temperature():
    assert gpe._run_in_scope(0.0, 4) is True
    assert gpe._run_in_scope(0.0, 5) is False       # RUNS_PER_TEMP[0.0] == 5
    assert gpe._run_in_scope(1.5, 199) is True
    assert gpe._run_in_scope(1.5, 200) is False
    assert gpe._run_in_scope(0.7, 0) is False        # unknown temperature


def test_load_matching_rows_filters_scope(tmp_path):
    rows = [
        ("A", "P0", "sentiment", "gemma", 0.0, 0, "positive"),    # in
        ("A", "P0", "sentiment", "gemma", 1.5, 199, "neutral"),   # in
        ("A", "P0", "sentiment", "gemma", 1.5, 200, "neutral"),   # out: run bound
        ("A", "P9", "sentiment", "gemma", 0.0, 0, "positive"),    # out: unknown prompt
        ("A", "P0", "risk_topic", "gemma", 0.0, 0, "x"),          # out: unknown question
        ("A", "P0", "sentiment", "gemma", 0.7, 0, "x"),           # out: unknown temp
    ]
    p = tmp_path / "A.csv"
    pd.DataFrame(rows, columns=gpe.RESULT_COLUMNS).to_csv(p, index=False)
    got = gpe.load_matching_rows(p)
    assert len(got) == 2
    assert set(zip(got["temperature"], got["run"])) == {(0.0, 0), (1.5, 199)}


def test_load_matching_rows_rejects_legacy_file_without_prompt_id(tmp_path):
    p = tmp_path / "old.csv"
    pd.DataFrame([("A", "sentiment", "gemma", 0.0, 0, "positive")],
                 columns=["firm", "question", "model", "temperature", "run", "output"]
                 ).to_csv(p, index=False)
    assert len(gpe.load_matching_rows(p)) == 0


# --- rng / tokens ---------------------------------------------------

def test_seed_is_deterministic_and_key_sensitive():
    a = gpe._seed_for("AAPL", "P1", 1.5, 7)
    assert a == gpe._seed_for("AAPL", "P1", 1.5, 7)
    assert a != gpe._seed_for("AAPL", "P1", 1.5, 8)
    assert a != gpe._seed_for("AAPL", "P2", 1.5, 7)
    assert a != gpe._seed_for("MSFT", "P1", 1.5, 7)


def test_resolve_sentiment_token_ids_covers_variants():
    class FakeTok:
        # distinct id per surface form, deterministic
        def encode(self, s, add_special_tokens=False):
            return [abs(hash(s)) % 100000]

    ids = gpe.resolve_sentiment_token_ids(FakeTok())
    assert set(ids) == {"positive", "negative", "neutral"}
    for word, id_list in ids.items():
        assert 1 <= len(id_list) <= 4
        assert id_list == sorted(id_list)


# --- logit-margin recording (no model needed) -----------------------

def test_record_logit_margins_is_idempotent(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setattr(gpe, "LOGIT_CSV", tmp_path / "logit_margins.csv")

    class FakeTok:
        def decode(self, ids):
            return {10: "positive", 11: "neutral", 12: "negative"}.get(ids[0], "?")

    vocab = np.full(100, -20.0)
    vocab[10], vocab[11], vocab[12] = -0.2, -2.0, -5.0   # positive dominates
    token_ids = {"positive": [10], "neutral": [11], "negative": [12]}

    gpe.record_logit_margins("A", "P0", vocab, FakeTok(), token_ids)
    gpe.record_logit_margins("A", "P0", vocab, FakeTok(), token_ids)   # dup -> no-op
    out = pd.read_csv(gpe.LOGIT_CSV)
    assert len(out) == 1
    r = out.iloc[0]
    assert r["argmax_token_id"] == 10
    assert r["margin_logprob"] == pytest.approx(1.8, abs=1e-6)   # -0.2 - (-2.0)
    assert bool(r["argmax_is_sentiment"]) is True
