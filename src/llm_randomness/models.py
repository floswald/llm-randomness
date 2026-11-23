"""Pinned Hugging Face models, stored locally in data/models/<name>/.

Every model the code loads is listed in MODELS with the exact revision the paper used.
model_path() returns the local folder, downloading the pinned snapshot into it first if
it is missing (scripts/download_models.py fetches all of them in one go). A REVISION
file in each folder records the commit, so a folder holding other weights is refused.

Repos not in MODELS (e.g. a small model passed on the command line for quick tests) are
loaded from the regular Hugging Face cache instead.
"""
from pathlib import Path

from .paths import MODELS_DIR

# repo -> pinned revision
MODELS = {
    "unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit": "6b06e97d84a334c3ec934d61d4f5c80fb2b889d6",  # MLX runs, ~16 GB
    "unsloth/gemma-4-26B-A4B-it": "60941ad6341d0b7af91277ff25c4175f08b56819",              # optional CUDA backend, ~52 GB
    "mlx-community/gemma-2-2b-it-4bit": "2c715097ff9c081a6ac1e5cd239e2ac756b5bd99",
    "mlx-community/gemma-2-2b-4bit": "2da7060bea6e767e27d7a776f834071ba69bd3ba",           # base, not instruction-tuned
    "mlx-community/Qwen3-0.6B-4bit": "73e3e38d981303bc594367cd910ea6eb48349da8",           # tokenizer for token counts
}


def local_dir(repo: str) -> Path:
    return MODELS_DIR / repo.split("/")[-1]


def is_downloaded(repo: str) -> bool:
    d = local_dir(repo)
    rev = d / "REVISION"
    return rev.exists() and rev.read_text().strip() == MODELS[repo] and (d / "config.json").exists()


def download(repo: str) -> Path:
    """Download the pinned snapshot of `repo` into data/models/<name>/."""
    from huggingface_hub import snapshot_download

    d, rev = local_dir(repo), MODELS[repo]
    existing = d / "REVISION"
    if existing.exists() and existing.read_text().strip() != rev:
        raise RuntimeError(f"{d} holds revision {existing.read_text().strip()}, expected {rev}. "
                           f"Remove the folder to download the pinned revision.")
    d.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo, revision=rev, local_dir=d)
    existing.write_text(rev + "\n")
    return d


def model_path(repo: str, revision: str | None = None) -> str:
    """Local path to load `repo` from. Pinned repos come from data/models/ (downloaded on
    first use); a `revision` other than the pinned one is an error. Other repos come from
    the Hugging Face cache."""
    if repo in MODELS:
        if revision is not None and revision != MODELS[repo]:
            raise ValueError(f"{repo}: revision {revision} is not the pinned {MODELS[repo]}")
        return str(local_dir(repo) if is_downloaded(repo) else download(repo))
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=revision)


def tokenizer_path(repo: str) -> str:
    """Path to load only the tokenizer of a pinned repo: data/models/ if the model is
    there, else just the pinned tokenizer files (a few MB) from Hugging Face."""
    if is_downloaded(repo):
        return str(local_dir(repo))
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=MODELS[repo],
                             allow_patterns=["*.json", "*.txt", "*.model", "*.jinja"])
