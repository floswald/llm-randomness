# cbsugpu06-A40-gemma-2026-11-13T1515

- **Status:** complete
- **Code:** `main` @ `f47eba0`, no local changes
- **Machine:** `cbsugpu06.biohpc.cornell.edu` (BioHPC, Slurm `bioslurm` job 36789, partition `gpu`). The run used 1x NVIDIA A40 (46 GB, cc 8.6, `CUDA_VISIBLE_DEVICES=0`); the node has 2, so `hardware.json` lists both. Driver 595.112.07, 2x Xeon Gold 6330, 503 GB RAM, Rocky Linux 9.8. Details in `hardware.json`.
- **Supersedes / superseded by:** n/a. A fresh run on `main` after #37. The earlier A40 run, `cbsugpu06-A40-gemma-2026-11-12T1418`, used PR #28 code @ `155bab5`. Sibling run: `cbsugpu10-A6000-gemma-2026-11-13T1515`.
- **Reporting thread:** PR #33: [START](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6857069570), [progress](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6857805317), END (linked from the results PR)

## Steps

| Step | Outcome |
|---|---|
| 2 install | ok (rc=0, 14 min). Python 3.11.4 venv (miniconda; the node's system Python is 3.9). pip upgraded first (known issue 1). `torch torchvision` from the cu128 index, then `requirements.txt` + `requirements-cuda.txt`. torch `2.11.0+cu128` was not replaced, and `import torchvision` worked without a fix. transformers 5.23.0, bitsandbytes 0.50.2, accelerate 1.15.0. |
| 3 `pytest tests/` | **124 passed, 2 skipped** as documented (rc=0, 11 s); no workaround needed. Known issues 3 and 4 are fixed on `main` (#37). |
| 6 `run_protocol_gemma.py --backend cuda` | 100/100 firms, 0 failures, rc=0. Step 6 took 5h23m (15:29:56Z to 20:53:09Z), including a ~60 s fresh model download. Per firm: mean 192 s, min 180, max 225. 4-bit, seed 0, `unsloth/gemma-4-26B-A4B-it` @ `60941ad6`. Peak GPU memory was not recorded. Nothing was written to `data/` (`git status data/` was clean). |

## Results

- **T=0:** all 100 firms give a single answer (19,800 `Neutral`, 200 `Negative`; the Negative firm is MO).
- **T=1.5:** 38 of 100 firms give a single answer; the mean is 2.09 distinct answers per firm, and the max is 10.
- **Regressions:** 99/100 firms have return data (no Yahoo data for EA). T=0: coefficient -0.0718 (t = -0.264), sd 0 across the 200 runs. T=1.5: 153 of 200 runs produce a valid regression, with mean coefficient -0.104 and sd 0.113.

## Comparisons

Outputs are compared on (firm, temperature, run), 20,000 outputs per temperature.

| Comparison run | Code | T=0 identical | T=1.5 identical |
|---|---|---|---|
| `cbsugpu06-A40-gemma-2026-11-12T1418` (same GPU) | PR #28 @ `155bab5` | 20,000 | 20,000. All 100 per-firm CSVs and the combined CSV are byte-identical |
| `cbsugpu10-A6000-gemma-2026-11-12T1418` (RTX 6000 Ada) | PR #28 @ `155bab5` | 20,000 | 19,508 (74 firms differ in at least one run) |
| Paper `data/gemma_200runs_2temps_combined.csv` (MLX) | `main` | 0 exact, 19,400 ignoring case | 2,572 exact, 19,114 ignoring case |
| `il-lv39-m1-m4max40c-gemma-2026-11-13T1511` (MLX, M4 Max) | `main` @ `f47eba0` | 0 exact, 19,400 ignoring case | 2,673 exact, 19,183 ignoring case |
| `PCPEM52119-M4-gemma-2026-11-13` (MLX, M4) | `main` | 0 exact, 19,400 ignoring case | 2,698 exact, 19,180 ignoring case |
| `PTL11077-M1Pro10c-gemma-2026-11-13` (MLX, M1 Pro) | `main` | 0 exact, 19,400 ignoring case | 2,554 exact, 19,135 ignoring case |

- **CUDA vs MLX:** CUDA writes `Neutral` where MLX writes `neutral`, so no output matches exactly. Ignoring case, T=0 differs on 3 firms: BA, MMM and NSC against the paper, the M4 Max and the M4, and BA, MMM and VRSN against the M1 Pro.
- **Regression CSV vs the earlier A40 run:** not byte-identical, even though every raw output is. Coef, se, t and p differ by at most 1.3e-6 (same 353 runs, same n), because the Yahoo Finance returns are fetched live at run time and changed slightly between the two days. The difference is not caused by the hardware.

## Findings

- None needing a code change. Known issues 1 and 2 are handled in the environment (pip upgrade; torch and torchvision from the same index). Issues 3, 4 and 8 no longer occur on `main`.
- The regressions are not exactly reproducible between days, because returns are re-fetched from Yahoo at run time (see Comparisons; differences around 1e-7). The raw sentiment outputs are not affected.
