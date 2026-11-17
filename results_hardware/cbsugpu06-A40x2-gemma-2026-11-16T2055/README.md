# cbsugpu06-A40x2-gemma-2026-11-16T2055

- **Status:** complete
- **Requested in:** #49 (does splitting the model across two GPUs explain the all-`neutral` T=0 result on `cv-ai`?)
- **Code:** `main` @ `b9a8d2b`, no local changes
- **Machine:** `cbsugpu06.biohpc.cornell.edu` (BioHPC, Slurm `bioslurm` job 37109, partition `gpu`). The run used **both** NVIDIA A40s (46 GB each, cc 8.6, `CUDA_VISIBLE_DEVICES=0,1`). Driver 595.112.07, 2x Xeon Gold 6330, 503 GB RAM, Rocky Linux 9.8. Details in `hardware.json`.
- **Supersedes / superseded by:** n/a. Same setup as `cbsugpu06-A40-gemma-2026-11-13T1515` (1x A40, `main` @ `f47eba0`), with only `--gres=gpu:A40:2` changed in `job.sbatch`.
- **Reporting thread:** PR #33: [START](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6928947143), [progress](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6929613039), END (linked from the results PR)

## Both GPUs held model weights

`nvidia-smi-midrun-37109.txt` was taken from a second `srun --overlap` step after the first 3 firms. One `python` process (pid 146617) holds 8,194 MiB on GPU 0 and 8,280 MiB on GPU 1. For 4-bit, the loader (`_layer_devices` in `src/llm_randomness/providers/gemma_cuda.py`) divides the decoder layers across `torch.cuda.device_count()` GPUs when `--device auto`, whatever the free memory. GPU 0 gets about 3 fewer layers because it also holds the embeddings and vision tower. The mid-run memory is lower than the full model because it was sampled early in the run.

## Steps

| Step | Outcome |
|---|---|
| 2 install | ok (rc=0, 12 min). Python 3.11.4 venv (miniconda). pip upgraded first. torch `2.11.0+cu128` was not replaced, and `import torchvision` worked without a fix. transformers 5.23.0, bitsandbytes 0.50.2, accelerate 1.15.0. |
| 3 `pytest tests/` | **124 passed, 2 skipped** (rc=0, 12 s); no workaround needed. |
| 6 `run_protocol_gemma.py --backend cuda` | 100/100 firms, 0 failures, rc=0. Step 6 took 6h12m (21:03:30Z to 03:15:48Z, 2026-11-16 to 17). Per firm: mean 222 s, min 211, max 247, against a mean of 192 s on 1x A40 (about 15% slower with the split). 4-bit, seed 0, `unsloth/gemma-4-26B-A4B-it` @ `60941ad6`. Nothing was written to `data/`. |

## Results

- **T=0:** all 100 firms give a single answer (19,800 `Neutral`, 200 `Negative`; **MO is `Negative`**).
- **T=1.5:** 38 of 100 firms give a single answer; the mean is 2.09 distinct answers per firm, and the max is 10.
- **Regressions:** 99/100 firms have return data (no Yahoo data for EA). T=0: coefficient -0.0718 (t = -0.264), sd 0 across the 200 runs. T=1.5: 153 of 200 runs produce a valid regression, with mean coefficient -0.104 and sd 0.113.

## Outcome of the test (#49)

**The output is byte-identical to the 1x A40 run.** The combined CSV (`gemma_200runs_2temps_combined.csv`) and all 100 per-firm CSVs match `cbsugpu06-A40-gemma-2026-11-13T1515` exactly, at both temperatures. Splitting the model across two A40s does not change the output, and MO stays `Negative` at T=0. The first case in the issue applies: the `cv-ai` difference does not come from the split. It comes from something else about `cv-ai`, such as the RTX 3060 itself (28 SMs against 84, which can change the kernels chosen) or the older driver (580.178.04 against 595.112.07). This run cannot separate those two.

## Comparisons

Outputs are compared on (firm, temperature, run), 20,000 outputs per temperature.

| Comparison run | GPUs | T=0 identical | T=1.5 identical |
|---|---|---|---|
| `cbsugpu06-A40-gemma-2026-11-13T1515` | 1x A40 | 20,000 | 20,000 |
| `cbsugpu06-A40-gemma-2026-11-12T1418` | 1x A40 (PR #28 code) | 20,000 | 20,000 |
| `cbsugpu10-A6000-gemma-2026-11-13T1515` | 1x RTX 6000 Ada | 20,000 | 19,508 |
| `cv-ai-RTX3060x2-gemma-2026-11-16T1504` | 2x RTX 3060 | 19,800 | 19,497 |
| `cv-ai-RTX3060x2-gemma-2026-11-13T1546` | 2x RTX 3060 | 19,800 | 19,497 |
| Paper `data/gemma_200runs_2temps_combined.csv` (MLX) | | 0 exact, 19,400 ignoring case | 2,572 exact, 19,114 ignoring case |

### T=0 differences

- **Against both 1x A40 runs:** none.
- **Against `cv-ai` (both runs):** 200 rows, all for **MO**. `cv-ai` gives `Neutral` in all 200 runs; this run gives `Negative` in all 200. No other firm differs.

### T=1.5 differences against `cv-ai-RTX3060x2-gemma-2026-11-16T1504`

503 of 20,000 rows differ (84 firms; ignoring case, 462 rows in 76 firms). The firms with the most differing rows are MO (108), VRSN (77), NSC (50), WST (25), UNP (17), BA (15), EA (12) and DG (11); the median differing firm has 2 rows. These are the same firms where the other CUDA runs and the MLX runs disagree at T=1.5, so the split does not appear to move the T=1.5 outputs in a different way from the other changes of hardware.

## Findings

- None needing a code change. No new issues came up.
- The regression CSV is not byte-identical to the 1x A40 run's (differences up to 1.5e-6 in `t`, same 353 runs and the same n), because the Yahoo Finance returns are fetched live at run time. The raw sentiment outputs are not affected.
