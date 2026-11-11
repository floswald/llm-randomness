# Run cv-ai-RTX3060x2-gemma-2026-11-11T1257

Gemma-4-26B-A4B (CUDA backend, bnb 4-bit) — README Quickstart steps 2, 3, 6 on
machine `cv-ai` (2× RTX 3060 12 GB; see `hardware.json`), code at
`cuda-kv-cache-align` @ `37c1fa3` (KV-cache reuse aligned with MLX + mlx-vlm-style
chunked prefill, 2048 tokens/step; PR #28). Prompt and agent version: `PROMPT.md`.
Driver script: `run_steps.sh`.

Supersedes the stopped runs `cv-ai-RTX3060x2-gemma-2026-11-11` (uncached, on
`cd9c146`) and `cv-ai-RTX3060x2-gemma-2026-11-11T1033` (one-pass prefill, OOM on GIS).

## Results

| Step | Outcome | Log |
|---|---|---|
| 2 install (fresh `.venv`, torch+torchvision from cu128 index, `requirements*.txt`) | exit 0 | `step2-install.txt`, `pip-freeze.txt` |
| 3 `pytest tests/` | exit 2 — collection errors in `test_gemma_cache.py`, `test_gemma_nexttoken.py` (import `mlx` on Linux) | `step3-pytest.txt` |
| 3 `pytest tests/ --ignore` those two | exit 1 — 121 passed, 1 failed (`test_cli.py::test_gemma_cli_recomputes_total_per_firm_with_n_runs`: CUDA auto-selected, mocked `run_all` bypassed; known, reported on PR #25) | `step3-pytest-ignore-mlx.txt` |
| 6 `run_protocol_gemma.py --backend cuda` | exit 0 — 100/100 firms, 0 `[FAILED]` | `step6-run.txt` |

Step 6 timing: 2026-11-11T13:01:04-05:00 → 18:45:28-05:00, wall clock 5:44:24
(`/usr/bin/time -v`). Per firm (400 calls incl. prefill): mean 206 s, max 257 s.
Max host RSS 4.2 GiB; GPU use observed ≈ 8.8 GiB per card mid-run. GIS
(27,675 tokens, the firm that OOMed in run T1033) completed.

Output distribution (`data/gemma_200runs_2temps_combined.csv`, 40,000 rows):

| T | outputs | firms with >1 distinct output |
|---|---|---|
| 0.0 | `neutral` × 20,000 | 0 / 100 |
| 1.5 | `neutral` 19,705, `negative` 222, 73 other strings (mostly gibberish/multilingual) | 52 / 100 |

Regressions: 99/100 firms have return data; 141/400 (temperature, run) pairs
produced a valid regression (all at T=1.5; T=0 has zero-variance tone).

## Files

- `results_gemma/` — per-firm CSVs + `manifest.json`
- `data/` — the combined CSV, regression table and t-stat figures. The script
  writes these to the repo's tracked `data/`; they were copied here and `data/`
  was restored to the committed version so this run does not overwrite the
  reference outputs.
