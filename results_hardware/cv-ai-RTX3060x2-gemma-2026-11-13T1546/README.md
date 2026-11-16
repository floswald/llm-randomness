# cv-ai-RTX3060x2-gemma-2026-11-13T1546

- **Status:** complete
- **Code:** `main` @ `f47eba0`, no local changes
- **Machine:** `cv-ai`, AMD Ryzen 9 5900X (12C/24T), 30 GB RAM, 2x NVIDIA GeForce RTX 3060 12 GB (cc 8.6, model split across both with `--device auto`), driver 580.178.04, torch `2.11.0+cu128`, Ubuntu 26.04.1 LTS, Python 3.13.11. Details in `hardware.json`.
- **Supersedes / superseded by:** n/a (fresh run on `main`; the previous run on this machine, `cv-ai-RTX3060x2-gemma-2026-11-11T1257`, was on PR #28 @ `37c1fa3`)
- **Reporting thread:** PR #33 ([START](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6857832871), [progress](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6858547859), [END](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6865120125)); results PR #45
- **Driver script:** `run_steps.sh`; prompt in `PROMPT.md`; timestamps in `timeline.txt`.

## Steps

| Step | Outcome |
|---|---|
| 2 install | ok (exit 0). pip upgraded first; torch `2.11.0+cu128` and torchvision `0.26.0+cu128` from the cu128 index, unchanged after `pip install -r requirements.txt -r requirements-cuda.txt`; 2 CUDA devices. No environment fixes. Log `step2-install.txt`, versions `pip-freeze.txt`. |
| 3 `pytest tests/` | **124 passed, 2 skipped** as documented (exit 0), no workaround. Log `step3-pytest.txt`. |
| 6 `run_protocol_gemma.py` | 100/100 firms, 0 failed, exit 0. Wall clock 5:23:01 (15:49:03Z → 21:12:04Z), 4-bit, model weights from the local HF cache. Per firm (400 calls): mean 193 s, min 172 s, max 239 s (VRSN); first ~40 firms ≈ 177 s, later firms slower. Max host RSS 4.3 GiB; ≈ 8.2–8.7 GiB used per GPU (observed with `nvidia-smi` mid-run). Log `step6-run_protocol_gemma.txt`. |

## Results

From the raw per-firm CSVs (outputs compared case-insensitively):

- **T=0:** 100/100 firms give a single answer; all 20,000 outputs are `neutral` (no firm is `negative`).
- **T=1.5:** 48/100 firms give a single answer; mean 1.97 distinct answers per firm, max 10 (VRSN). 19,705 `neutral`, 222 `negative`, 73 other strings (mostly gibberish or multilingual text).
- **Regressions:** 99/100 firms have return data (no Yahoo data for EA). T=0 has no valid regression (zero variance in tone). T=1.5: 141 of 200 runs produce a valid regression, mean coefficient -0.0505, SD 0.129.

## Comparisons

All on 40,000 (firm, temperature, run) rows; "identical" ignores case unless stated.

| Comparison run | Code | Backend | T=0 identical | T=1.5 identical | Byte-identical firm files |
|---|---|---|---|---|---|
| `cv-ai-RTX3060x2-gemma-2026-11-11T1257` (same machine) | `37c1fa3` | CUDA | 100% | 100% | **100/100** |
| `cbsugpu06-A40-gemma-2026-11-13T1515` | `f47eba0` | CUDA | 99.0% (MO differs) | 97.7% (24/100 firms fully identical) | 16/100 |
| paper `data/gemma_200runs_2temps_combined.csv` | – | MLX | 96.0% (BA, MMM, MO, NSC differ) | 95.2% | – |
| `il-lv39-m1-m4max40c-gemma-2026-11-13T1511` | `f47eba0` | MLX | 96.0% (BA, MMM, MO, NSC) | 95.5% | 0/100 |
| `PCPEM52119-M4-gemma-2026-11-13` | `3ee413f` | MLX | 96.0% (BA, MMM, MO, NSC) | 95.6% | 0/100 |
| `PTL11077-M1Pro10c-gemma-2026-11-13` | `3ee413f` | MLX | 96.0% (BA, MMM, MO, VRSN) | 95.4% | 0/100 |

- **Reproducible on this machine:** the output is byte-identical to the earlier run on this machine (different commit, but the same Gemma CUDA path), so the 2x RTX 3060 setup is deterministic run to run.
- **RTX 3060 vs A40 (same commit, both CUDA 4-bit):** at T=0, MO is `neutral` here and `negative` on the A40. Because this run has no `negative` firm at T=0, the T=0 regression cannot be estimated at all, whereas the A40 gets a coefficient of -0.072. At T=1.5, 97.7% of rows match.
- **CUDA vs MLX:** CUDA writes `Neutral`/`Negative` where MLX writes `neutral`/`negative`, so only ~6.4% of outputs match exactly. Ignoring case, at T=0 the MLX runs (and the paper) say `negative` for 4 firms where this run says `neutral`. At T=1.5 this run (like the A40) produces many more off-label outputs than MLX: 52 vs 23 firms (paper) with more than one answer.
- **Regressions vs the paper:** the paper has T=0 coefficient -0.135 and T=1.5 mean -0.140 (SD 0.036, 200/200 valid runs); this run has no T=0 estimate and T=1.5 mean -0.051 (SD 0.129, 141/200 valid).

## Findings

- No code changes and no environment workarounds were needed. Known issues 1–4 were not hit (fixed on `main` by #37).
- Step 6's stdout is block-buffered when redirected to a file, so per-firm progress lines only appear at the end; progress was tracked from CSV timestamps. Setting `PYTHONUNBUFFERED=1` would fix this (invocation only). Reported in the [progress comment](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6858547859).
- RTX 3060 and A40 differ at T=0 on MO on the same commit, which removes the T=0 regression on this machine (see Comparisons). Reported in the END comment.
