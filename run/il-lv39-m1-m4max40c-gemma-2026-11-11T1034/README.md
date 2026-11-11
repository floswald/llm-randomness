# Run il-lv39-m1-m4max40c-gemma-2026-11-11T1034

This run repeats README Quickstart steps 2, 3 and 6 using the Gemma MLX backend. It restarts the earlier run on the branch agreed across machines in https://github.com/floswald/llm-randomness/pull/25#issuecomment-6800038098. It supersedes `il-lv39-m1-m4max40c-gemma-2026-11-11` (on `cd9c146`).

- **Code:** branch `cuda-kv-cache-align` (PR #28, stacked on #25) at `618f703`. No local changes. PR #28 touches only `gemma_cuda.py`.
- **Machine:** see `hardware.json` (Mac Studio Mac16,9, Apple M4 Max, 40-core GPU, 64 GB, macOS 27.2/26B123). The hostname `il-lv39-m1` is only a label; the machine is an M4.
- **Prompts and agent version:** see `PROMPT.md`.

| Step | Command | Result | Log |
|---|---|---|---|
| 2 | `python3 -m venv .venv && pip install -r requirements.txt` (Python 3.12.13) | ok; mlx 0.32.4, mlx-vlm 0.7.12; `requirements-lock.txt` is identical to the previous run's | `logs/step2_venv.log` |
| 3 | `pytest tests/` | 136 passed, 3 skipped | `logs/step3_pytest.log` |
| 6 | `python scripts/run_protocol_gemma.py --results-dir run/<id>/results_gemma` | exit 0, 15:35:47Z to 16:25:39Z (49.9 min, about 25–32 s per firm), peak memory 20.6 GB | `logs/step6_run_protocol_gemma.log` |

- **Model:** `unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit` at revision `6b06e97d84a3`, loaded from the local HF cache.
- **Yahoo:** EA has no price data, so 99 of 100 firms have returns.
- **Outputs:** `--results-dir` redirects only the raw per-firm files (`results_gemma/`). The combined CSV, regressions and figures are still written to `data/`. They were copied to `data/` here, and the tracked `data/gemma_*` files were then restored.

| Temperature | Coefficient mean | SD | n |
|---|---|---|---|
| 0.0 | −0.138624 | 0 | 99 |
| 1.5 | −0.136110 | 0.031547 | 99 |

## Comparison of raw outputs

Numbers come from `compare.py`; the output is in `logs/compare.log`.

| Compared with | T=0.0 identical | T=1.5 identical |
|---|---|---|
| Paper (`data/` @ 618f703) | 100.0% | 76.6% |
| 2026-11-10 venv-reference (same machine, older mlx) | 100.0% | 76.7% |
| `il-lv39-m1-m4max40c-gemma-2026-11-11` (`cd9c146`, same machine, same lock) | 100.0% | **100.0%** |

The raw `results_gemma/` and the combined CSV are byte-identical to the `cd9c146` run, so PR #28 has no effect on the MLX path. Regression coefficients differ from that run by at most 1.8e-7, which comes from re-downloading the Yahoo returns about 2 h later.

Lars + Claude (Opus 5.5) on il-lv39-m1
