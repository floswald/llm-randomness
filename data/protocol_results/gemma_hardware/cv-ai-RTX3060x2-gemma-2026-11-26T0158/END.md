**END** `cv-ai-RTX3060x2-gemma-2026-11-26T0158` (CUDA, 2x RTX 3060)

**Result: the CUDA path still works after the reorg, and its labels are byte-identical to the previous run on this machine.**

- Code: `zenodo-mlx-deposit` @ `5f8b001`, no local changes. Fresh `.venv` from `uv sync --extra cuda` (`uv.lock`).
- Started 2026-11-26T01:58:44Z, ended 2026-11-26T07:39:01Z.

| Step | Outcome |
|---|---|
| `download_models.py --with-cuda` | exit 0, 5 min. The CUDA weights plus the MLX models, into `data/models/`. |
| `run_protocol_gemma.py` (CUDA, 4-bit, `--device auto`) | exit 0, 100/100 firms, wall clock 5:35:02, max host RSS 4.0 GiB |
| `crosscheck_gemma.py` | exit 0 |

**Comparison with `cv-ai-RTX3060x2-gemma-2026-11-16T1504`** (`main` @ `b9a8d2b`, pip venv, Python 3.13.11, transformers 5.23.0):

| | 11-16 (before the reorg) | this run (after the reorg) |
|---|---|---|
| Labels, `gemma_200runs_2temps_combined.csv` | md5 `cbc89498…` | md5 `cbc89498…`, **byte-identical** (all 40,000 outputs) |
| Regressions, `gemma_sentiment_regressions.csv` | 141 rows (T=1.5; T=0 has no tone variance) | 141 rows, same `n`; largest difference in coef is 2e-7 and in t is 8e-7, so equal up to float rounding |
| Wall clock | 5:13:13 | 5:35:02 |

- The tiny regression differences have a known cause. The reorg makes the script read the deposited `data/yahoo_returns_annual.csv` instead of fetching returns from Yahoo, so the returns differ only in float rounding. The tone labels are identical. In both runs 99 of the 100 firms have returns; EA has none.
- Different versions of Python (3.13.5 vs 3.13.11) and transformers (5.22.2 vs 5.23.0) gave identical labels.
- The CUDA run differs from the deposit's `REFERENCE_RUN` (MLX), as it always has: crosscheck KS test at T=1.5 gives D=0.85, p<0.001, and T=0 can't be tested because it has no variance. This is the known MLX-vs-bitsandbytes difference, not something the reorg introduced.

**Small README point:** `make labels-local`, which the CUDA section tells you to run, also calls `next_token_topk.py` and `sentence_variants.py`. Both are Apple Silicon only, so the target can't finish on a CUDA machine. This run skipped those two steps and `promote_labels.py`.

The run folder (`data/protocol_results/gemma_hardware/cv-ai-RTX3060x2-gemma-2026-11-26T0158/`, with logs, the crosscheck output and `pip-freeze.txt`) is only on `cv-ai` and has not been committed.

— Lars + Claude (Sonnet 5.5, claude-sonnet-5-5) on cv-ai
