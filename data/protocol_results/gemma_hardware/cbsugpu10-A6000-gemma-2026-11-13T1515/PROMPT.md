# Launching prompt for run `cbsugpu10-A6000-gemma-2026-11-13T1515`

- Agent: Claude Code, model **Claude Opus 5.5** (`claude-opus-5-5`)
- Operator: Lars Vilhuber
- Agent host: `cbsulogin.biohpc.cornell.edu` (BioHPC login node); job dispatched via Slurm cluster `bioslurm`, partition `gpu`, node `cbsugpu10`
- Code: branch `main` @ `f47eba0`, no local code changes
- Date: 2026-11-13 (dispatched ~15:15Z)
- Sibling run from the same prompt: `cbsugpu06-A40-gemma-2026-11-13T1515`. The P100 nodes (cbsugpu02, cbsugpu03) are skipped: pre-Ampere GPUs are not supported (HARDWARE-GEMMA-REPORTING.md, known issue 5).
- Re-run on current `main` (post-#37), as requested in PR #33 ("have everybody run everything again, branching from `main`"). Earlier run on this GPU: `cbsugpu10-A6000-gemma-2026-11-12T1418` (PR #28 code @ `155bab5`).

## Prompt (verbatim)

> Do a full run on this machine as per https://github.com/floswald/llm-randomness/blob/main/HARDWARE-GEMMA-REPORTING.md for all eligible hardware

## Agent's configuration choices (environment / invocation only, no code changes)

- "All eligible hardware" on BioHPC `bioslurm` partition `gpu`: 1x A40 (cbsugpu06) and 1x RTX A6000-class (cbsugpu10, Slurm label `A6000`). One run per GPU type, one GPU each.
- Run-ID timestamp `T1515` is UTC (dispatch time).
- Python: `venv` from `/home/lv39/miniconda3/bin/python3` (3.11.4); the nodes' system python is 3.9, too old for `transformers>=5.6`. The venv's pip is upgraded first (known issue 1).
- Step 2: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`, then `pip install -r requirements.txt -r requirements-cuda.txt`. The job stops if torch is replaced by the requirements step. If `import torchvision` fails, torchvision is reinstalled from the same index (environment only).
- HF cache, pip cache and TMPDIR on per-job node-local scratch (`$SLURM_TMPDIR`); weights are downloaded fresh.
- Step 3: `pytest tests/` as documented; only if it fails, re-run with `--ignore` on the two MLX-only test files (known issue 3, fixed by #37).
- Step 6: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_protocol_gemma.py --backend cuda --results-dir results_hardware/cbsugpu10-A6000-gemma-2026-11-13T1515/results_gemma --output-dir results_hardware/cbsugpu10-A6000-gemma-2026-11-13T1515` (defaults: 4bit, `--device auto`). 24h wall clock; `STEPS=6` resubmission resumes pending firms if needed.
- Script: `job.sbatch` in this directory; hardware specs collected on the compute node by `collect_hardware.py`.
