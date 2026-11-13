"""CLI argument-wiring tests -- no real API/network/mlx calls. Verifies the exact trap
flagged during the provider lift: --n-runs must recompute the derived TOTAL_PER_FIRM in
lockstep (deepseek, gemma), or a short run can never reach "complete".
"""
import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "scripts"


def _run_script_main(script_path, argv):
    """Load a scripts/*.py module fresh (each has its own module-level `import ... as`
    binding to the provider, so re-importing per test avoids state leaking between
    tests) and call its main() under a patched sys.argv."""
    module_globals = runpy.run_path(str(script_path), run_name="_not_main")
    with patch.object(sys, "argv", [str(script_path)] + argv):
        module_globals["main"]()
    return module_globals


def test_deepseek_cli_recomputes_total_per_firm_with_n_runs(tmp_path):
    filings = tmp_path / "filings"
    filings.mkdir()
    (filings / "AAPL.txt").write_text("excerpt")
    results = tmp_path / "results"

    from llm_randomness.providers import deepseek as ds
    with patch.object(ds, "build_client", return_value=MagicMock()), \
         patch.object(ds, "run_all", return_value=[]) as mock_run_all, \
         patch.object(ds, "combine_results", return_value=None):
        argv = ["--api-key", "fake-key", "--filings-dir", str(filings),
                "--results-dir", str(results), "--n-runs", "3", "--skip-regression"]
        _run_script_main(SCRIPTS / "run_protocol_deepseek.py", argv)

    assert mock_run_all.called
    assert ds.N_RUNS == 3
    assert ds.TOTAL_PER_FIRM == len(ds.QUESTIONS) * len(ds.TEMPERATURES) * 3


def test_gemma_cli_recomputes_total_per_firm_with_n_runs(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "AAPL.txt").write_text("excerpt")
    results = tmp_path / "results"

    from llm_randomness.providers import gemma as gm
    with patch.object(gm, "run_all", return_value=None) as mock_run_all, \
         patch.object(gm, "combine_results", return_value=None):
        # --backend mlx pinned explicitly: "auto" resolves to "cuda" on Linux, which would
        # call run_all_cuda (unmocked, a real multi-minute model load) instead of run_all.
        # This test only checks CLI arg-wiring, not backend dispatch -- irrelevant which
        # backend, so pin the one that's actually mocked.
        argv = ["--corpus-dir", str(corpus), "--results-dir", str(results),
                "--backend", "mlx", "--n-runs", "3", "--skip-regression"]
        _run_script_main(SCRIPTS / "run_protocol_gemma.py", argv)

    assert mock_run_all.called
    assert gm.N_RUNS == 3
    assert gm.TOTAL_PER_FIRM == len(gm.QUESTIONS) * len(gm.TEMPERATURES) * 3


def test_openai_cli_sets_n_runs_directly_no_derived_total(tmp_path):
    filings = tmp_path / "filings"
    filings.mkdir()
    (filings / "AAPL.txt").write_text("excerpt")
    results = tmp_path / "results"

    from llm_randomness.providers import openai_gpt as oa
    with patch.object(oa, "build_client", return_value=MagicMock()), \
         patch.object(oa, "run_all", return_value=[]) as mock_run_all, \
         patch.object(oa, "combine_results", return_value=None):
        argv = ["--api-key", "fake-key", "--filings-dir", str(filings),
                "--results-dir", str(results), "--n-runs", "3", "--skip-regression"]
        _run_script_main(SCRIPTS / "run_protocol_openai_gpt.py", argv)

    assert mock_run_all.called
    assert oa.N_RUNS == 3


def test_deepseek_cli_requires_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    filings = tmp_path / "filings"
    filings.mkdir()
    import pytest
    with pytest.raises(SystemExit):
        _run_script_main(SCRIPTS / "run_protocol_deepseek.py", ["--filings-dir", str(filings)])


def test_anthropic_cli_sets_n_runs_directly_no_derived_total(tmp_path):
    filings = tmp_path / "filings"
    filings.mkdir()
    (filings / "AAPL.txt").write_text("excerpt")
    results = tmp_path / "results"

    from llm_randomness.providers import anthropic as claude
    with patch.object(claude, "build_client", return_value=MagicMock()), \
         patch.object(claude, "run_all", return_value=[]) as mock_run_all, \
         patch.object(claude, "combine_results", return_value=None):
        argv = ["--api-key", "fake-key", "--filings-dir", str(filings),
                "--results-dir", str(results), "--n-runs", "3", "--skip-regression"]
        _run_script_main(SCRIPTS / "run_protocol_anthropic.py", argv)

    assert mock_run_all.called
    assert claude.N_RUNS == 3


def test_anthropic_cli_requires_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    filings = tmp_path / "filings"
    filings.mkdir()
    import pytest
    with pytest.raises(SystemExit):
        _run_script_main(SCRIPTS / "run_protocol_anthropic.py", ["--filings-dir", str(filings)])
