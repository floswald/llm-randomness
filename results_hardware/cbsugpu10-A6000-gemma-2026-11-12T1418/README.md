# Run `cbsugpu10-A6000-gemma-2026-11-12T1418`

Gemma 4 26B-A4B (4-bit, `--backend cuda`) protocol run on the PR #28 code, `cuda-kv-cache-align` @ `155bab5`, which has the same code as chunked-prefill `37c1fa3`. This is the A6000-class baseline on `37c1fa3` that PR #25 (comment 6803334171) and PR #33 (comment 6831521663) asked for.

| | |
|---|---|
| Host / GPU | `cbsugpu10.biohpc.cornell.edu`, 1× NVIDIA RTX 6000 Ada Generation 48 GB (cc 8.9; requested as Slurm gres `A6000`), driver 595.112.07 |
| Scheduler | Slurm `bioslurm`, job 36656, partition `gpu` |
| Stack | Python 3.11.4, torch 2.11.0+cu128, transformers 5.22.2, bitsandbytes 0.50.2, accelerate 1.15.0 |
| Model | `unsloth/gemma-4-26B-A4B-it` @ `60941ad6341d0b7af91277ff25c4175f08b56819`, seed 0 |
| Wall clock | job 19:19:58Z to 22:52:49Z; step 6 took 3h22m (19:30:52Z to 22:52:48Z) |
| Per firm | mean 120 s (median 120, range 112–156), 100/100 firms, 0 failures |

## Steps

- **2** (fresh venv + requirements): rc=0. torch stays `2.11.0+cu128` after the requirements install, and torchvision imports.
- **3** (`pytest tests/`): rc=2 because of the known MLX import collection errors. Re-run with `--ignore` on the two MLX-only files: 121 passed, 1 failed (`test_cli.py::test_gemma_cli_recomputes_total_per_firm_with_n_runs`, the known failure on PR #25).
- **6** (`run_protocol_gemma.py --backend cuda`): rc=0.

## Results (sentiment, 100 firms × 200 runs × 2 temperatures)

- **T=0:** every firm gives a single answer (19,800 Neutral, 200 Negative; the Negative firm is MO). The regression coefficient is -0.0718 (t = -0.264) and the same in all 200 runs.
- **T=1.5:** 36 of 100 firms give a single answer; the mean is 2.17 distinct outputs per firm (max 10). 158 of 200 runs produce a valid regression; the coefficient averages -0.088 (sd 0.100).
- **Same GPU, previous code (`…-2026-11-11T1038` on `618f703`):** T=0 matches on 20,000 of 20,000 outputs. T=1.5 matches on 19,519 of 20,000 outputs, run by run.
- **A40, previous code (`cbsugpu06-A40-gemma-2026-11-11T1038`):** T=0 matches on 20,000 of 20,000.
- **cv-ai RTX 3060×2 on `37c1fa3` (`cv-ai-RTX3060x2-gemma-2026-11-11T1257`):** 99 of 100 firms agree at T=0. MO is Negative here and Neutral on cv-ai, so there are 19,800 matching outputs.

Files: `PROMPT.md` (launching prompts, verbatim), `hardware.json`, `manifest.json`, `pip-freeze.txt`, `job.sbatch`, `timeline.txt`, and step logs. The derived files `gemma_200runs_2temps_combined.csv`, `gemma_sentiment_regressions.csv` and `gemma_tstat_distribution_temp{00,15}.pdf` were copied out of `data/` (issue #30 workaround). Per-firm CSVs are in `results_gemma/`, which is gitignored and not committed; the combined CSV holds the same data.
