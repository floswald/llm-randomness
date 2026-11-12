# il-lv39-m1-m4max40c-gemma-2026-11-11T1034

- **Status:** complete, superseded
- **Code:** `cuda-kv-cache-align` (PR #28) @ `618f703`, no local changes
- **Machine:** Mac Studio (Mac16,9), Apple M4 Max (16-core CPU 12P+4E, 40-core GPU), 64 GB unified memory, macOS 27.2 (26B123), Python 3.12.13, MLX backend. The hostname `il-lv39-m1` is only a label; this machine is an M4. Details are in `hardware.json`.
- **Supersedes:** `il-lv39-m1-m4max40c-gemma-2026-11-11`. **Superseded by:** `il-lv39-m1-m4max40c-gemma-2026-11-11T1306` (PR #28 moved to 37c1fa3)
- **Reporting thread:** this run predates PR #33 and was reported on PR #25: [START](https://github.com/floswald/llm-randomness/pull/25#issuecomment-6800064370), [END](https://github.com/floswald/llm-randomness/pull/25#issuecomment-6801267422)
- **Provenance branch** (includes the raw per-firm `results_gemma/`): `run/il-lv39-m1-m4max40c-gemma-2026-11-11T1034`

## Steps

| Step | Outcome |
|---|---|
| 2 install | ok; fresh `.venv`, `pip install -r requirements.txt`; mlx 0.32.4, mlx-vlm 0.7.12 (`pip-freeze.txt`) |
| 3 `pytest tests/` | 136 passed, 3 skipped; no workaround needed |
| 6 `python scripts/run_protocol_gemma.py --results-dir run/<run-id>/results_gemma` | 100/100 firms ok, exit 0, wall clock 49.9 min, per firm mean 29.8 s, min 22 s, max 48 s, peak memory 20.6 GB |

- Model: `unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit` at revision `6b06e97d84a3`, loaded from the local HF cache.
- This code predates #31 (`--output-dir`). The four derived files were written to the tracked `data/`, copied here, and `data/` was then restored with `git checkout`.
- The MLX path writes no `manifest.json`.

## Results

- T=0: all 100 firms gave a single unique answer across 200 runs (`neutral` 19,200, `negative` 800).
- T=1.5: 0 firms gave a single unique answer; mean 2.42 unique answers per firm, max 6. The two most common answers were `neutral` (16,510) and `Neutral` (2,674).
- Regressions: 400/400 valid. Mean coefficient −0.138624 (SD 0) at T=0 and −0.136110 (SD 0.031547) at T=1.5. n = 99 firms with return data (EA has no Yahoo data for 2025).

## Comparisons

Share of raw outputs identical to each comparison, from `compare.py` (output in `logs/compare.log`):

| Compared with | T=0 | T=1.5 |
|---|---|---|
| Paper `data/` @ 618f703 | 100.0% | 76.6% |
| 2026-11-10 venv-reference (same machine, older mlx) | 100.0% | 76.7% |
| `il-lv39-m1-m4max40c-gemma-2026-11-11` (cd9c146) | 100.0% | 100.0% (byte-identical) |

All three M4 runs (`cd9c146`, `618f703`, `37c1fa3`) give byte-identical raw outputs, so PR #28 does not affect the MLX path. The 23% gap from the paper at T=1.5 comes from package versions (#23).

## Findings

- Package versions drive T=1.5 differences from the paper (#23, open).
- Yahoo returns change between downloads; EA was dropped (#24, open). Coefficients differ across these runs by at most 1.8e-7.
- `--results-dir` did not cover the derived outputs in `data/` (#30). Fixed by #31 (`--output-dir`), after these runs.

`README-original-run.md` is the README written at the time of the run.

Lars + Claude (Opus 5.5) on il-lv39-m1
