# Run il-lv39-m1-m4max40c-gemma-2026-11-11

This run covers the README Quickstart steps 2, 3 and 6 using the Gemma MLX backend.

- **Code:** PR #25 head `cd9c146`. No code was changed.
- **Machine:** see `hardware.json` (Mac Studio Mac16,9, Apple M4 Max, 40-core GPU, 64 GB, macOS 27.2/26B123). The hostname `il-lv39-m1` is only a label; the machine is an M4.
- **Prompt and agent version:** see `PROMPT.md`.

| Step | Command | Result | Log |
|---|---|---|---|
| 2 | `python3 -m venv .venv && pip install -r requirements.txt` (Python 3.12.13) | ok; mlx 0.32.4, mlx-vlm 0.7.12 (see `requirements-lock.txt`) | `logs/step2_venv.log` |
| 3 | `pytest tests/` | 136 passed, 3 skipped | `logs/step3_pytest.log` |
| 6 | `python scripts/run_protocol_gemma.py` | exit 0, 13:30:22Z to 14:20:16Z (49.9 min), peak memory 20.6 GB | `logs/step6_run_protocol_gemma.log` |

- **Model:** `unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit` at revision `6b06e97d84a3`, loaded from the local HF cache.
- **Yahoo:** EA has no price data ("Data doesn't exist"), so 99 of 100 firms have returns.

## Outputs

- `results_gemma/`: one raw output file per firm.
- `data/`: the 4 outputs from step 6. The tracked `data/gemma_*` files were restored to their committed versions afterwards.

| Temperature | Coefficient mean | SD | n |
|---|---|---|---|
| 0.0 | −0.138624 | 0 | 99 |
| 1.5 | −0.136110 | 0.031547 | 99 |

## Comparison of raw outputs

`compare.py` produced the numbers below; the output is in `logs/compare.log`.

| Compared with | T=0.0 identical | T=1.5 identical |
|---|---|---|
| Paper (`data/` at cd9c146) | 100.0% | 76.6% |
| 2026-11-10 venv-reference (same machine, older mlx) | 100.0% | 76.7% |
| 2026-11-10 venv-latest (same machine, same mlx/mlx-vlm) | 100.0% | **100.0%** |

On the same hardware with the same mlx stack, the T=1.5 outputs reproduce bit for bit. The 2026-11-10 venv-latest lock file differs from this one only in `miniaudio` and `typer`. The roughly 23% divergence from the paper follows the package versions, as described in #23.

Lars + Claude (Opus, 5.5)
