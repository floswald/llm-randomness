# PTL11077-M1Pro10c-gemma-2026-11-13

- **Status:** complete
- **Code:** `main` @ `3ee413f`, no local changes
- **Machine:** MacBook Pro (`MacBookPro18,3`), Apple M1 Pro (10-core: 8P+2E), 32GB unified memory, macOS 15.7.7. Full specs in `hardware.json`.
- **Supersedes / superseded by:** n/a
- **Reporting:** not posted to PR #33/#25 by explicit instruction -- this README and the results PR are the only record of this run.

## Steps

| Step | Outcome |
|---|---|
| 2 install | fresh venv (`.venv-hwrun`), Python 3.13.5, `pip install -r requirements.txt`; no environment fixes needed. Full package list in `pip-freeze.txt`. |
| 3 `pytest tests/` | 136 passed, 3 skipped -- matches the M4 Max MLX baseline exactly, no `--ignore` needed (MLX is present, so the two MLX-marked test files run rather than skip at collection, as they would on Linux). |
| 6 `run_protocol_gemma.py` | 100/100 firms ok, exit 0, 157.7 min wall clock (2h38m), ~1.3min/firm average (model weights were already cached locally, so this excludes any download time). |

## Results

- **T=0:** 100/100 firms returned a single unique answer across all 200 runs (fully deterministic at this config).
- **T=1.5:** 0/100 firms had a single unique answer; mean 2.32 unique answers per firm, max 5.
- **Regressions:** 400/400 (temperature, run) pairs produced a valid regression; 99/100 firms have return data (EA has no Yahoo data, consistent with every other machine in this campaign). Mean coefficient -0.122439 (SD 0) at T=0.0, -0.124512 (SD 0.0261) at T=1.5.

## Comparisons

Share of raw outputs identical to (case-normalized, exact string match):

| Compared with | T=0 | T=1.5 |
|---|---|---|
| Paper (`data/` @ `3ee413f`) | 98.0% | 97.72% |
| MLX, M4 Max (`il-lv39-...-T1306`, `37c1fa3`) | 98.0% | 97.71% |
| CUDA, A6000 (`cbsugpu10-...-T1418`, `37c1fa3`) | 97.0% | 95.71% |
| CUDA, A40 (`cbsugpu06-...-T1418`, `37c1fa3`) | 97.0% | 95.68% |
| CUDA, 2x RTX3060 (`cv-ai-...-T1257`, `37c1fa3`) | 96.0% | 95.42% |

At T=0, the 2 firms where this run disagrees with the M4 Max run are **NSC** and **VRSN** -- both plausibly near-tied first-token logits rather than a systematic divergence, consistent with the tail-log-prob instability already documented for this model (#27, and the chunked-prefill validation on PR #28). This machine (M1 Pro MLX) agrees more closely with the other MLX machine (M4 Max) and the paper than with any CUDA machine at both temperatures, as expected: MLX vs CUDA differs in quantization scheme (#27) on top of whatever hardware-driven differences exist within each backend.

## Findings

None. No code changes, no environment fixes needed. One pre-existing portability issue (`transformers/audio_utils.py` UserWarning about mel filters on import) is harmless noise, unrelated to this run -- `transformers` pulls in audio-model code this package never calls.
