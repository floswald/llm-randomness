# Run cv-ai-RTX3060x2-gemma-2026-11-11 (STOPPED; superseded)

- Machine: cv-ai, AMD Ryzen 9 5900X, 31GB RAM, 2x NVIDIA GeForce RTX 3060 12GB, driver 580.178.04 (see `hardware.json`)
- Code: PR #25 head `cd9c146`, unmodified
- Agent: Claude Code, Opus 5.5 (`claude-opus-5-5`); prompts in `PROMPT.md`

| Step | Result | Log |
|---|---|---|
| 2 venv + install | OK, but the PyPI torchvision is cu130 vs torch cu128, so `AutoProcessor` fails. Fixed in the env only: `torchvision==0.26.0+cu128` | `step2-install.txt`, `step2b-torchvision-cu128.txt`, `pip-freeze.txt` |
| 3 `pytest tests/` | collection error: 2 MLX test files import `mlx` before `importorskip`. With them ignored: 121 passed, 1 failed (`test_cli.py::test_gemma_cli_recomputes_total_per_firm_with_n_runs` mocks the MLX `run_all`, but Linux auto-selects CUDA) | `step3-pytest*.txt` |
| 6 `run_protocol_gemma.py --backend cuda` (4bit, device auto) | ran at ~12s/generation (no KV-cache reuse) → ~5.5 days projected; **stopped by request** after 1 complete firm (CPT, 400 rows, all `Neutral`) + CSX partial (105 rows) | `step6-*.txt`, `results_gemma/` |

Then the CUDA session was aligned with MLX (KV-cache reuse, pure-temperature sampling, same EOS/decode): commit `1fc8773`, PR #28. Validation is in `validate_cuda_cache.{py,txt,json}`. The test sequence was restarted on that code in a new run directory.
