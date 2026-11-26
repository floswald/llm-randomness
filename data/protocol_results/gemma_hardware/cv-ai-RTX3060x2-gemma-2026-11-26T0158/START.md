**START** `cv-ai-RTX3060x2-gemma-2026-11-26T0158` (CUDA, 2x RTX 3060), replacing the START above

**Correction:** the run announced above was on `main` (9d94c5c), not on this PR's code. It was stopped after about 6 minutes, before any firm finished. This run replaces it.

Purpose: check that the Gemma CUDA path still works after the reorg. Nothing else is being tested.

- Code: `zenodo-mlx-deposit` @ `5f8b001`, no local changes.
- Environment: the old `.venv` was removed and rebuilt with `uv sync --extra cuda` from `uv.lock`; `uv sync --locked` confirms it matches. Python 3.13.5, torch 2.11.0+cu128, transformers 5.22.2, bitsandbytes 0.50.2.
- Steps, from the README section *Gemma on NVIDIA GPUs*: `download_models.py --with-cuda`, then the CUDA protocol step of `make labels-local` (`run_protocol_gemma.py --results-dir results_gemma --output-dir data/protocol_results/gemma_hardware/cv-ai-RTX3060x2-gemma-2026-11-26T0158`), then `crosscheck_gemma.py`. Not run: `pytest`, `promote_labels.py` (it would change `REFERENCE_RUN`), and `next_token_topk.py` / `sentence_variants.py` (Apple Silicon only). Driver: `data/protocol_results/gemma_hardware/cv-ai-RTX3060x2-gemma-2026-11-26T0158/run_steps.sh`.
- Machine: `cv-ai`, 2x NVIDIA GeForce RTX 3060 12 GB, `--device auto`.
- Started: 2026-11-26T01:58:43Z
- Compared against: `cv-ai-RTX3060x2-gemma-2026-11-16T1504` (on `main` @ b9a8d2b: 100/100 firms, all 20,000 T=0 outputs `neutral`, 5:13:13 wall clock).

— Lars + Claude (Sonnet 5.5, claude-sonnet-5-5) on cv-ai
