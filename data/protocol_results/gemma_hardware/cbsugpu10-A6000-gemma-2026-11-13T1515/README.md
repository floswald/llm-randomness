# cbsugpu10-A6000-gemma-2026-11-13T1515

- **Status:** complete
- **Code:** `main` @ `f47eba0`, no local changes
- **Machine:** `cbsugpu10.biohpc.cornell.edu` (BioHPC, Slurm `bioslurm` job 36790, partition `gpu`). The run used 1x NVIDIA RTX 6000 Ada Generation (49 GB, cc 8.9; Slurm label `A6000`). Driver 595.112.07, 2x AMD EPYC 9554 (256 threads), 503 GB RAM, Rocky Linux 9.8. Details in `hardware.json`.
- **Supersedes / superseded by:** n/a. A fresh run on `main` after #37. The earlier run on this node, `cbsugpu10-A6000-gemma-2026-11-12T1418`, used PR #28 code @ `155bab5`. Sibling run: `cbsugpu06-A40-gemma-2026-11-13T1515`.
- **Reporting thread:** PR #33: [START](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6857070087), END (linked from the results PR)

## Steps

| Step | Outcome |
|---|---|
| 2 install | ok (rc=0, 11 min). Python 3.11.4 venv (miniconda; the node's system Python is 3.9). pip upgraded first (known issue 1). `torch torchvision` from the cu128 index, then `requirements.txt` + `requirements-cuda.txt`. torch `2.11.0+cu128` was not replaced, and `import torchvision` worked without a fix. transformers 5.23.0, bitsandbytes 0.50.2, accelerate 1.15.0. |
| 3 `pytest tests/` | **124 passed, 2 skipped** as documented (rc=0, 11 s); no workaround needed. |
| 6 `run_protocol_gemma.py --backend cuda` | 100/100 firms, 0 failures, rc=0. Step 6 took 3h17m (02:19:38Z to 05:36:58Z), including a ~50 s fresh model download. Per firm: mean 117 s, min 111, max 135. 4-bit, seed 0, `unsloth/gemma-4-26B-A4B-it` @ `60941ad6`. Peak GPU memory was not recorded. Nothing was written to `data/` (`git status data/` was clean). |

## Results

- **T=0:** all 100 firms give a single answer (19,800 `Neutral`, 200 `Negative`; the Negative firm is MO).
- **T=1.5:** 36 of 100 firms give a single answer; the mean is 2.17 distinct answers per firm, and the max is 10.
- **Regressions:** 99/100 firms have return data (no Yahoo data for EA). T=0: coefficient -0.0718 (t = -0.264), sd 0 across the 200 runs. T=1.5: 158 of 200 runs produce a valid regression, with mean coefficient -0.088 and sd 0.100.

## Comparisons

Outputs are compared on (firm, temperature, run), 20,000 outputs per temperature.

| Comparison run | Code | T=0 identical | T=1.5 identical |
|---|---|---|---|
| `cbsugpu10-A6000-gemma-2026-11-12T1418` (same GPU) | PR #28 @ `155bab5` | 20,000 | 20,000 |
| `cbsugpu06-A40-gemma-2026-11-13T1515` (A40) | `main` @ `f47eba0` | 20,000 | 19,508 (74 firms differ in at least one run) |
| `cbsugpu06-A40-gemma-2026-11-12T1418` (A40) | PR #28 @ `155bab5` | 20,000 | 19,508 |
| Paper `data/gemma_200runs_2temps_combined.csv` (MLX) | `main` | 0 exact, 19,400 ignoring case | 2,565 exact, 19,098 ignoring case |
| `il-lv39-m1-m4max40c-gemma-2026-11-13T1511` (MLX, M4 Max) | `main` @ `f47eba0` | 0 exact, 19,400 ignoring case | 2,665 exact, 19,156 ignoring case |
| `PCPEM52119-M4-gemma-2026-11-13` (MLX, M4) | `main` | 0 exact, 19,400 ignoring case | 2,710 exact, 19,178 ignoring case |
| `PTL11077-M1Pro10c-gemma-2026-11-13` (MLX, M1 Pro) | `main` | 0 exact, 19,400 ignoring case | 2,569 exact, 19,142 ignoring case |

- **Same GPU, new code:** the raw outputs are identical to yesterday's run on this node, so the code changes between PR #28 and `main` @ `f47eba0` do not affect the outputs.
- **A6000 vs A40:** T=0 identical; T=1.5 differs in 492 of 20,000 outputs, the same as yesterday, so the GPU-to-GPU difference is stable across days.
- **CUDA vs MLX:** CUDA writes `Neutral` where MLX writes `neutral`, so no output matches exactly. Ignoring case, T=0 differs on 3 firms: BA, MMM and NSC against the paper, the M4 Max and the M4, and BA, MMM and VRSN against the M1 Pro.

## Findings

- None needing a code change. Known issues 1 and 2 are handled in the environment (pip upgrade; torch and torchvision from the same index). Issues 3, 4 and 8 no longer occur on `main`.
- The regressions use live Yahoo returns (see the sibling A40 README), so the regression CSV is not expected to be byte-identical to earlier days. The raw sentiment outputs are not affected.
