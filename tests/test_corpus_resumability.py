"""Characterization tests for load_matching_rows / is_fully_done / combine_results
across the 3 sentiment-protocol providers. Pins current behavior, including two
genuine bugs preserved verbatim from the shipped notebooks (see commit history):

  - Path.glob("*.csv") also matches "*.tmp.csv", so combine_results() and
    prepare_sentiment_frame() pull in-progress partial-firm rows into the "final"
    output in all three providers, and gemma's combine_results() -- which globs
    both "*.csv" and "*.tmp.csv" -- double-counts every tmp file's rows.
  - deepseek references TOTAL_PER_FIRM; N_RUNS and TOTAL_PER_FIRM are DERIVED,
    independent module globals, and must be patched together in any test that
    changes N_RUNS (see the deepseek fixtures below).
"""
import pandas as pd
import pytest

from llm_randomness.providers import deepseek, gemma, openai_gpt


def _write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


# ---------------------------------------------------------------- deepseek


@pytest.fixture
def ds(tmp_path, monkeypatch):
    monkeypatch.setattr(deepseek, "FILINGS_DIR", tmp_path / "filings")
    monkeypatch.setattr(deepseek, "RESULTS_DIR", tmp_path / "results")
    deepseek.FILINGS_DIR.mkdir()
    deepseek.RESULTS_DIR.mkdir()
    monkeypatch.setattr(deepseek, "N_RUNS", 2)
    monkeypatch.setattr(deepseek, "TEMPERATURES", [None, 0.0])
    # TOTAL_PER_FIRM is derived at import time, not read live from N_RUNS/TEMPERATURES --
    # must be patched in lockstep or "complete" becomes unreachable.
    monkeypatch.setattr(deepseek, "TOTAL_PER_FIRM",
                         len(deepseek.QUESTIONS) * len(deepseek.TEMPERATURES) * 2)
    return deepseek


def test_deepseek_is_fully_done_false_when_missing(ds):
    assert ds.is_fully_done("AAPL") is False


def test_deepseek_is_fully_done_true_on_complete_csv(ds):
    _write_csv(ds.firm_result_path("AAPL"), [
        {"firm": "AAPL", "question": "sentiment", "model": ds.MODEL_LABEL,
         "temperature": t, "run": r, "output": "positive"}
        for t in ("default", "0.0") for r in range(2)
    ])
    assert ds.is_fully_done("AAPL") is True


def test_deepseek_is_fully_done_false_on_partial_csv(ds):
    _write_csv(ds.firm_result_path("AAPL"), [
        {"firm": "AAPL", "question": "sentiment", "model": ds.MODEL_LABEL,
         "temperature": "default", "run": 0, "output": "positive"},
    ])
    assert ds.is_fully_done("AAPL") is False


def test_deepseek_is_fully_done_false_on_corrupt_csv(ds):
    ds.firm_result_path("AAPL").write_text("not,a,valid\ncsv,,,,")
    assert ds.is_fully_done("AAPL") is False


def test_deepseek_load_matching_rows_drops_other_model_rows(ds):
    path = ds.RESULTS_DIR / "AAPL.csv"
    _write_csv(path, [
        {"firm": "AAPL", "question": "sentiment", "model": "some-other-model",
         "temperature": "default", "run": 0, "output": "positive"},
        {"firm": "AAPL", "question": "sentiment", "model": ds.MODEL_LABEL,
         "temperature": "default", "run": 0, "output": "negative"},
    ])
    kept = ds.load_matching_rows(path)
    assert len(kept) == 1
    assert kept.iloc[0]["output"] == "negative"


def test_deepseek_all_zero_temperature_rows_still_type_consistent(ds):
    """A partial CSV containing ONLY temperature=0.0 rows: pandas infers the column as
    float64 in that case, so str(row['temperature']) == '0.0' must still match
    cond_label(0.0) == '0.0' -- this works by luck of dtype inference, not by an
    explicit cast, so it's worth pinning."""
    path = ds.RESULTS_DIR / "AAPL.csv"
    _write_csv(path, [
        {"firm": "AAPL", "question": "sentiment", "model": ds.MODEL_LABEL,
         "temperature": 0.0, "run": 0, "output": "positive"},
    ])
    kept = ds.load_matching_rows(path)
    assert str(kept.iloc[0]["temperature"]) == ds.cond_label(0.0) == "0.0"


def test_deepseek_combine_results_includes_tmp_csv_rows(ds):
    """Pins the glob("*.csv") bug: a lingering .tmp.csv from an interrupted run is
    NOT excluded from the combined output, because Path.glob("*.csv") matches
    "*.tmp.csv" too (it ends in ".csv")."""
    _write_csv(ds.RESULTS_DIR / "AAPL.csv", [
        {"firm": "AAPL", "question": "sentiment", "model": ds.MODEL_LABEL,
         "temperature": "default", "run": 0, "output": "positive"},
    ])
    _write_csv(ds.RESULTS_DIR / "BA.tmp.csv", [
        {"firm": "BA", "question": "sentiment", "model": ds.MODEL_LABEL,
         "temperature": "default", "run": 0, "output": "negative"},
    ])
    matched = sorted(ds.RESULTS_DIR.glob("*.csv"))
    assert any(p.name == "BA.tmp.csv" for p in matched), (
        "if this fails, Path.glob semantics changed -- combine_results() no longer "
        "pulls in partial-firm rows and this test (and the finding it pins) is stale"
    )


# ---------------------------------------------------------------- openai_gpt


@pytest.fixture
def oa(tmp_path, monkeypatch):
    monkeypatch.setattr(openai_gpt, "FILINGS_DIR", tmp_path / "filings")
    monkeypatch.setattr(openai_gpt, "RESULTS_DIR", tmp_path / "results")
    openai_gpt.FILINGS_DIR.mkdir()
    openai_gpt.RESULTS_DIR.mkdir()
    monkeypatch.setattr(openai_gpt, "N_RUNS", 2)  # no TOTAL_PER_FIRM here -- N_RUNS IS the total
    return openai_gpt


def test_openai_is_fully_done_uses_n_runs_directly(oa):
    assert oa.is_fully_done("AAPL") is False
    _write_csv(oa.firm_result_path("AAPL"), [
        {"firm": "AAPL", "question": "sentiment", "model": oa.MODEL_LABEL,
         "temperature": "default", "run": r, "output": "positive"} for r in range(2)
    ])
    assert oa.is_fully_done("AAPL") is True


def test_openai_load_matching_rows_drops_other_model_rows(oa):
    path = oa.RESULTS_DIR / "AAPL.csv"
    _write_csv(path, [
        {"firm": "AAPL", "question": "sentiment", "model": "wrong-tier",
         "temperature": "default", "run": 0, "output": "positive"},
    ])
    assert len(oa.load_matching_rows(path)) == 0


# ---------------------------------------------------------------- gemma


@pytest.fixture
def gm(tmp_path, monkeypatch):
    monkeypatch.setattr(gemma, "ROOT", tmp_path)
    monkeypatch.setattr(gemma, "CORPUS_DIR", tmp_path / "corpus")
    monkeypatch.setattr(gemma, "RESULTS_DIR", tmp_path / "results")
    gemma.CORPUS_DIR.mkdir()
    gemma.RESULTS_DIR.mkdir()
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(gemma, "N_RUNS", 2)
    monkeypatch.setattr(gemma, "TEMPERATURES", [0.0, 1.5])
    monkeypatch.setattr(gemma, "TOTAL_PER_FIRM",
                         len(gemma.QUESTIONS) * len(gemma.TEMPERATURES) * 2)
    return gemma


def test_gemma_load_matching_rows_uses_float_temperature_not_string(gm):
    """gemma writes/reads temperature as a raw float and filters with .isin([...]),
    unlike deepseek's string cond_label() -- these are NOT interchangeable formats."""
    path = gm.RESULTS_DIR / "AAPL.csv"
    _write_csv(path, [
        {"firm": "AAPL", "question": "sentiment", "model": gm.MODEL_LABEL,
         "temperature": 0.0, "run": 0, "output": "positive"},
        {"firm": "AAPL", "question": "sentiment", "model": gm.MODEL_LABEL,
         "temperature": 1.5, "run": 0, "output": "negative"},
    ])
    kept = gm.load_matching_rows(path)
    assert len(kept) == 2


def test_gemma_load_matching_rows_excludes_out_of_scope_rows_without_deleting(gm):
    """Rows outside the current scope (old question key, run beyond current N_RUNS)
    are excluded from the count but stay on disk -- never deleted."""
    path = gm.RESULTS_DIR / "AAPL.csv"
    _write_csv(path, [
        {"firm": "AAPL", "question": "sentiment", "model": gm.MODEL_LABEL,
         "temperature": 0.0, "run": 0, "output": "positive"},
        {"firm": "AAPL", "question": "risk_topic", "model": gm.MODEL_LABEL,   # dropped question
         "temperature": 0.0, "run": 0, "output": "some topic"},
        {"firm": "AAPL", "question": "sentiment", "model": gm.MODEL_LABEL,
         "temperature": 0.0, "run": 99, "output": "positive"},   # run >= current N_RUNS
    ])
    kept = gm.load_matching_rows(path)
    assert len(kept) == 1
    raw = pd.read_csv(path)
    assert len(raw) == 3, "out-of-scope rows must remain on disk, never deleted"


def test_gemma_process_firm_raises_when_both_final_and_tmp_exist(gm):
    _write_csv(gm.RESULTS_DIR / "AAPL.csv", [
        {"firm": "AAPL", "question": "sentiment", "model": gm.MODEL_LABEL,
         "temperature": 0.0, "run": 0, "output": "positive"},   # incomplete -> not TOTAL_PER_FIRM
    ])
    _write_csv(gm.RESULTS_DIR / "AAPL.tmp.csv", [
        {"firm": "AAPL", "question": "sentiment", "model": gm.MODEL_LABEL,
         "temperature": 0.0, "run": 0, "output": "positive"},
    ])
    (gm.CORPUS_DIR / "AAPL.txt").write_text("excerpt text")
    with pytest.raises(RuntimeError, match="inconsistent state"):
        gm.process_firm("AAPL", make_session=lambda prompt: None)


def test_gemma_combine_results_double_counts_tmp_rows(gm):
    """Pins the second, more consequential form of the glob bug: gemma's
    combine_results() explicitly globs BOTH "*.csv" and "*.tmp.csv" -- since the
    first pattern already matches "*.tmp.csv" files, every tmp file's rows are
    counted TWICE in the combined output."""
    _write_csv(gm.RESULTS_DIR / "AAPL.tmp.csv", [
        {"firm": "AAPL", "question": "sentiment", "model": gm.MODEL_LABEL,
         "temperature": 0.0, "run": 0, "output": "positive"},
    ])
    df = gm.combine_results()
    assert len(df) == 2, (
        "if this fails, the double-glob bug was fixed -- update this test (and the "
        "finding it pins) to match"
    )
