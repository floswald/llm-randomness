#!/usr/bin/env python3
"""Download the pinned models into data/models/ (gitignored).

By default this fetches the models of the default path (Apple Silicon / MLX), ~19 GB.
The full-precision weights for the alternative NVIDIA/CUDA backend (~52 GB) are only
downloaded with --with-cuda. The scripts also download a missing model on first use.
Each model folder also receives its license files (see LICENSES in
src/llm_randomness/models.py); for models already downloaded, only missing license files
are fetched.

Usage:
    python scripts/download_models.py                 # MLX models and tokenizers
    python scripts/download_models.py --with-cuda     # plus the ~52 GB full-precision weights for CUDA
    python scripts/download_models.py --repo mlx-community/Qwen3-0.6B-4bit
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm_randomness import models as M

CUDA_REPO = "unsloth/gemma-4-26B-A4B-it"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", nargs="+", choices=sorted(M.MODELS), help="download only these repos")
    p.add_argument("--with-cuda", action="store_true",
                   help=f"also download {CUDA_REPO} (~52 GB, only for --backend cuda on NVIDIA GPUs)")
    args = p.parse_args()

    repos = args.repo or [r for r in M.MODELS if args.with_cuda or r != CUDA_REPO]
    for repo in repos:
        if M.is_downloaded(repo):
            print(f"{repo}: already in {M.local_dir(repo)}")
            for f in M.download_licenses(repo):
                print(f"  added {f.name}")
            continue
        print(f"{repo} @ {M.MODELS[repo][:12]} -> {M.local_dir(repo)}")
        M.download(repo)
    print("done")


if __name__ == "__main__":
    main()
