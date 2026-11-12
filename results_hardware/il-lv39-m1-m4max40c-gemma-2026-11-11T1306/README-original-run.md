# Run il-lv39-m1-m4max40c-gemma-2026-11-11T1306

This run repeats README Quickstart steps 2, 3 and 6 using the Gemma MLX backend, on the PR #28 head that includes the approved chunked-prefill change for CUDA (`8377b82`). It supersedes `…T1034` (`618f703`), which superseded the first run (`cd9c146`).

- **Code:** `cuda-kv-cache-align` (PR #28, stacked on #25) at `37c1fa3`. No local changes. Outside `run/`, `618f703..37c1fa3` touches only `gemma_cuda.py`.
- **Machine:** see `hardware.json` (Mac Studio Mac16,9, Apple M4 Max, 40-core GPU, 64 GB, macOS 27.2/26B123). The hostname `il-lv39-m1` is only a label; the machine is an M4.
- **Prompts, the reason for this restart, and the agent version:** see `PROMPT.md`.

| Step | Command | Result | Log |
|---|---|---|---|
| 2 | `python3 -m venv .venv && pip install -r requirements.txt` (Python 3.12.13) | ok; `requirements-lock.txt` is identical to the previous runs' (mlx 0.32.4, mlx-vlm 0.7.12) | `logs/step2_venv.log` |
| 3 | `pytest tests/` | 136 passed, 3 skipped | `logs/step3_pytest.log` |
| 6 | `python scripts/run_protocol_gemma.py --results-dir run/<id>/results_gemma` | exit 0, 18:07:54Z to 18:57:44Z (49.8 min), peak memory 20.6 GB | `logs/step6_run_protocol_gemma.log` |

- **Yahoo:** EA has no price data, so 99 of 100 firms have returns.
- **Outputs:** the combined CSV, regressions and figures are written to `data/` regardless of `--results-dir`. They were copied to `data/` here, and the tracked files were then restored.

| Temperature | Coefficient mean | SD | n |
|---|---|---|---|
| 0.0 | −0.138624 | 0 | 99 |
| 1.5 | −0.136110 | 0.031547 | 99 |

## Comparison of raw outputs

The output of `compare.py` is in `logs/compare.log`.

| Compared with | T=0.0 identical | T=1.5 identical |
|---|---|---|
| Paper (`data/` @ 37c1fa3) | 100.0% | 76.6% |
| `…T1034` (`618f703`, same machine, same lock) | 100.0% | **100.0%** |

The raw `results_gemma/` and the combined CSV are byte-identical to `…T1034`, and so to the first `cd9c146` run as well. The chunked-prefill change does not affect MLX. Coefficients differ from `…T1034` by at most 1.2e-7, which comes from re-downloading the Yahoo returns.

Lars + Claude (Opus 5.5) on il-lv39-m1
