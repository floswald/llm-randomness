# Run cv-ai-RTX3060x2-gemma-2026-11-11T1033 (STOPPED; superseded)

- Machine: cv-ai, 2x RTX 3060 12GB (see `hardware.json`)
- Code: branch `cuda-kv-cache-align` @ `618f703` (KV-cached `CudaGemmaSession`, one-pass prefill)
- Agent: Claude Code, Opus 5.5 (`claude-opus-5-5`); prompts in `PROMPT.md`; steps scripted in `run_steps.sh`

| Step | Result | Log |
|---|---|---|
| 2 | OK: `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128` (installed together from the cu128 index) | `step2-install.txt`, `pip-freeze.txt` |
| 3 | `pytest tests/`: collection error (2 MLX files). With `--ignore`: 121 passed, 1 failed (known `test_cli` mock) | `step3-pytest*.txt` |
| 6 | ~3 min/firm (175–205 s). 41 firms complete; **GIS failed with CUDA OOM** in the one-pass prefill (27,675 tokens, the longest prompt of the 100). Stopped by request to switch to MLX-style chunked prefill | `step6-*.txt`, `results_gemma/` |

Follow-up: chunked prefill (2048 tokens/step, the mlx-vlm schedule) was added on PR #28 and validated in `validate_chunked_prefill.{py,txt,json}`. GIS and ORLY now prefill without OOM, at a peak of ≤ 9.0 GiB/card. The results here (one-pass prefill) are kept as a record and are NOT mixed into the restarted run.
