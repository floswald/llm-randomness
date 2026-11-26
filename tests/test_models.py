"""data/models/ lookup for pinned models -- offline, nothing is downloaded."""
import pytest

from llm_randomness import models as M

REPO = "mlx-community/Qwen3-0.6B-4bit"


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "MODELS_DIR", tmp_path)
    return tmp_path


def _fake_snapshot(d, revision):
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / "REVISION").write_text(revision + "\n")


def test_local_dir_is_repo_name(models_dir):
    assert M.local_dir(REPO) == models_dir / "Qwen3-0.6B-4bit"


def test_model_path_uses_local_folder_without_downloading(models_dir, monkeypatch):
    _fake_snapshot(M.local_dir(REPO), M.MODELS[REPO])
    monkeypatch.setattr(M, "download", lambda repo: pytest.fail("must not download"))
    assert M.model_path(REPO) == str(models_dir / "Qwen3-0.6B-4bit")
    assert M.tokenizer_path(REPO) == str(models_dir / "Qwen3-0.6B-4bit")


def test_wrong_revision_in_folder_is_not_used(models_dir):
    _fake_snapshot(M.local_dir(REPO), "0" * 40)
    assert not M.is_downloaded(REPO)
    with pytest.raises(RuntimeError, match="expected"):
        M.download(REPO)


def test_unpinned_revision_is_refused(models_dir):
    with pytest.raises(ValueError, match="not the pinned"):
        M.model_path(REPO, "0" * 40)


def test_providers_use_the_pinned_revisions():
    from llm_randomness.providers import gemma, gemma_variants
    assert gemma.GEMMA_REVISION == M.MODELS[gemma.GEMMA_REPO]
    assert gemma_variants.GEMMA2_REVISION == M.MODELS[gemma_variants.GEMMA2_REPO]


def test_every_pinned_model_has_license_files():
    assert set(M.LICENSES) == set(M.MODELS)
    for repo, files in M.LICENSES.items():
        assert files, repo
        assert all(url is not None or repo in M.NOTICE_TEXT for url in files.values())


def test_download_licenses_writes_notice_and_skips_existing(models_dir, monkeypatch):
    repo = "mlx-community/gemma-2-2b-it-4bit"
    d = M.local_dir(repo)
    d.mkdir(parents=True)
    for name in M.LICENSES[repo]:
        if name != "NOTICE":
            (d / name).write_text("already here")
    written = M.download_licenses(repo)   # offline: only NOTICE is missing, and it needs no URL
    assert written == [d / "NOTICE"]
    assert "ai.google.dev/gemma/terms" in (d / "NOTICE").read_text()
    assert M.download_licenses(repo) == []
