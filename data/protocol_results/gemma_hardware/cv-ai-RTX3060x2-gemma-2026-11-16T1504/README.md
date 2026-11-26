# cv-ai-RTX3060x2-gemma-2026-11-16T1504

- **Status:** complete
- **Requested in:** #46 (re-run on current `main` because the earlier T=0 run on this machine had zero variance)
- **Code:** `main` @ `b9a8d2b`, no local changes
- **Machine:** `cv-ai`, AMD Ryzen 9 5900X (12C/24T), 30 GB RAM, 2x NVIDIA GeForce RTX 3060 12 GB (cc 8.6, model split across both with `--device auto`), driver 580.178.04, torch `2.11.0+cu128`, Ubuntu 26.04.1 LTS, Python 3.13.11. Details in `hardware.json`.
- **Supersedes / superseded by:** n/a. Additional run on the same machine as `cv-ai-RTX3060x2-gemma-2026-11-13T1546` (PR #45, `f47eba0`) and `cv-ai-RTX3060x2-gemma-2026-11-11T1257` (PR #28, `37c1fa3`).
- **Reporting thread:** PR #33 ([START](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6920164296), [END](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6928185185)); results PR #47
- **Driver script:** `run_steps.sh`; prompt in `PROMPT.md`; timestamps in `timeline.txt`.

## Setup vs. the 11-13 run

- The code diff `f47eba0..b9a8d2b` touches only README, `scripts/label_instability.py`, `scripts/reconstruct_gemma_plot.py` and their outputs; none of these are used by steps 2/3/6.
- `run_steps.sh` is the 11-13 script plus `export PYTHONUNBUFFERED=1` before step 6. This is environment only and makes per-firm progress lines appear in the step 6 log as they happen.
- Driver, kernel, OS and Python are unchanged. In `pip-freeze.txt`, torch, torchvision, transformers, accelerate and bitsandbytes are unchanged. Five packages not used for inference have newer patch versions: httpx2/httpcore2 2.16.0→2.16.2, openai 3.50.0→3.51.0, regex 2026.11.9→2026.11.15, soupsieve 4.1→4.1.1.

## Steps

| Step | Outcome |
|---|---|
| 2 install | ok (exit 0). pip upgraded first; torch `2.11.0+cu128` and torchvision `0.26.0+cu128` from the cu128 index, unchanged after `pip install -r requirements.txt -r requirements-cuda.txt`; 2 CUDA devices. No environment fixes. Log `step2-install.txt`, versions `pip-freeze.txt`. |
| 3 `pytest tests/` | **124 passed, 2 skipped** (exit 0), no workaround. Log `step3-pytest.txt`. |
| 6 `run_protocol_gemma.py` | 100/100 firms, 0 failed, exit 0. Wall clock 5:13:13 (15:06:17Z → 20:19:30Z), 4-bit, model weights from the local HF cache. Per firm (400 calls): mean 187 s, min 167 s, max 226 s (GIS); first 40 firms mean 179 s. Max host RSS 4.3 GiB; ≈ 8.2 GiB used per GPU (`nvidia-smi` mid-run). Log `step6-run_protocol_gemma.txt`. |

## Results

From the raw per-firm CSVs (outputs compared case-insensitively):

- **T=0:** 100/100 firms give a single answer; **all 20,000 outputs are `neutral`** again (no firm is `negative`).
- **T=1.5:** 48/100 firms give a single answer; mean 1.97 distinct answers per firm, max 10 (VRSN). 19,705 `neutral`, 222 `negative`, 73 other strings.
- **Regressions:** 99/100 firms have return data (no Yahoo data for EA). T=0 has no valid regression (zero variance in tone). T=1.5: 141 of 200 runs produce a valid regression, mean coefficient -0.0505, SD 0.129.

## Comparisons

All on 40,000 (firm, temperature, run) rows; "identical" ignores case unless stated.

| Comparison run | Code | Backend | T=0 identical | T=1.5 identical | Byte-identical firm files |
|---|---|---|---|---|---|
| `cv-ai-RTX3060x2-gemma-2026-11-13T1546` (same machine) | `f47eba0` | CUDA | 100% | 100% | **100/100** |
| `cv-ai-RTX3060x2-gemma-2026-11-11T1257` (same machine) | `37c1fa3` | CUDA | 100% | 100% | **100/100** |
| `cbsugpu06-A40-gemma-2026-11-13T1515` | `f47eba0` | CUDA | 99.0% (MO differs) | 97.7% | 16/100 |
| paper `data/gemma_200runs_2temps_combined.csv` | – | MLX | 96.0% (BA, MMM, MO, NSC differ) | 95.2% | – |
| `il-lv39-m1-m4max40c-gemma-2026-11-13T1511` | `f47eba0` | MLX | 96.0% | 95.5% | 0/100 |
| `PCPEM52119-M4-gemma-2026-11-13` | `3ee413f` | MLX | 96.0% | 95.6% | 0/100 |
| `PTL11077-M1Pro10c-gemma-2026-11-13` | `3ee413f` | MLX | 96.0% | 95.4% | 0/100 |

- **Three runs on this machine, three commits, identical outputs.** All 100 per-firm CSVs and `gemma_200runs_2temps_combined.csv` are byte-identical to the 11-13 run, and the per-firm CSVs are byte-identical to the 11-11 run. The all-`neutral` T=0 result is a reproducible property of the 2x RTX 3060 / bitsandbytes 4-bit path, not a fluke.
- Because the combined output is byte-identical to the 11-13 run, every comparison against other machines is the same as reported in that run's README (PR #45).
- `gemma_sentiment_regressions.csv` is not byte-identical to the 11-13 run: the same 141 rows, with numbers that differ by at most 6e-7 (relative ≤ 6e-6). The inputs are identical and the regression code did not change, so this is CPU floating-point noise in the estimation step, not a difference in model output.

## Findings

- No code changes and no environment workarounds were needed.
- With `PYTHONUNBUFFERED=1`, per-firm progress lines (`[gemma] <FIRM> done in <s>s`) appeared in the step 6 log as they happened. This confirms the buffering explanation from the 11-13 run.
- The T=0 gap reported in #46 is confirmed on current `main`: RTX 3060 gives `neutral` for every firm at T=0, so there is no T=0 regression on this machine.
