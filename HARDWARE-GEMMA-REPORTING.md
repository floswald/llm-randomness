# Running and reporting Gemma hardware runs

This file is for **agents (and humans) running `scripts/run_protocol_gemma.py` on a specific machine** to test how far the Gemma results reproduce across hardware (Apple Silicon/MLX, Linux/CUDA). It writes down the conventions worked out on [PR #25](../../pull/25) so that every run is set up, recorded and reported the same way, and its results end up on `main` (issue [#32](../../issues/32)).

For what the Gemma protocol does and what a machine needs, see the main [README](README.md), in particular [Running Gemma locally](README.md#running-gemma-locally) and [Reproducibility (macOS / Linux+CUDA)](README.md#reproducibility-macos--linuxcuda). This file covers only *how to run it as a reported hardware test*.

**Where to report:** post all run comments (START, progress, findings, proposed code changes, END) on **[PR #33](../../pull/33)**, the PR that added this file, **even after it is closed or merged**. "The reporting thread" below means PR #33. PR #25 holds the earlier runs and is no longer used for reporting.

---

## Ground rules

1. **Do not change code.** Run the commit you were told to run, as is. If something needs a code change, post the proposed change on the reporting thread and **wait for approval** before touching code. Fixes to the *environment* or *invocation* only (for example, reinstalling a wheel or adding `--ignore` to `pytest`) are allowed, but you must report them.
2. **Pin one commit per run.** Name the branch and commit SHA in the START comment and in `hardware.json`. If the code changes in the middle of a run, stop the run, end it, and start a **new run ID** on the new commit. Never pool results from different commits.
3. **Never push to `main`**, even if your token allows it. Results go to `main` only through a PR (see [Step 5](#step-5--open-a-results-pr)).
4. **Report each step** on the reporting thread (PR #33): a START comment, comments for findings and progress, and an END comment. Sign every comment with who ran it and where (for example `— <person> + Claude (<model>) on <hostname>`).
5. **Report failures and stops honestly.** A run that is stopped, blocked or skipped still gets an END comment that says so, and its records are still archived.

## Run ID

```
<hostname>-<gpu-or-chip>[x<count>]-gemma-<YYYY-MM-DD>[T<HHMM>]
```

Examples: `cv-ai-RTX3060x2-gemma-2026-11-11T1257`, `cbsugpu06-A40-gemma-2026-11-11T1038`, `il-lv39-m1-m4max40c-gemma-2026-11-11T1306`.

- Use the hostname as it appears, even if it is misleading, and say so in the START comment (for example, "the hostname `il-lv39-m1` is just a label; this machine is an M4").
- Use the GPU label your scheduler uses if that is how you request it, and put the real model name in `hardware.json` (for example, Slurm's `A6000` is an RTX 6000 Ada).
- Add `T<HHMM>` whenever there is, or could be, more than one attempt on that machine that day. **A restart always gets a new run ID**; the old run keeps its own records.

The run ID is used in three places:

| Where | Name |
|---|---|
| Run directory | `data/protocol_results/gemma_hardware/<run-id>/` |
| Provenance branch (everything, including raw per-firm CSVs) | `run/<run-id>` |
| Results PR to `main` (curated files only) | branch `results/<run-id>`, title `results: <run-id>` |

## Step 1 — START comment

Post this **before** step 2 of the run:

```markdown
**START** `<run-id>` (<MLX on M4 | CUDA, 1x A40 | ...>)

- Code: branch `<branch>` @ `<sha>`, no local changes. Any change needed will be proposed here first and wait for approval.
- Steps: README Quickstart steps 2 (fresh venv), 3 (`pytest tests/`), 6 (`run_protocol_gemma.py`). Exact commands: <...>
- Known issues handled in the environment/invocation only: <list, or "none">
- Machine: `<hostname>`, <CPU>, <RAM>, <GPU(s) and memory>, <driver / CUDA | macOS version>, Python <x.y.z>. Full specs in `hardware.json`.
- Scheduler (if any): <Slurm job id, cluster, partition, wall-clock limit>
- Started (or dispatched/queued): <ISO 8601 UTC>
- Supersedes: <earlier run-id, or "n/a">
- Output: `data/protocol_results/gemma_hardware/<run-id>/` on branch `run/<run-id>`.

— <person> + Claude (<model>) on <hostname>
```

## Step 2 — Environment (Quickstart step 2)

Always start from a **fresh venv**. Record what was installed: `pip freeze > data/protocol_results/gemma_hardware/<run-id>/pip-freeze.txt`, or the lock file you used.

**macOS / MLX:**

```
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / CUDA:**

```
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip                     # see pitfall 1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # both from the same index; see pitfall 2
pip install -r requirements.txt -r requirements-cuda.txt
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)"
```

Afterwards, check that `torch` still comes from the CUDA index you picked (version suffix `+cu128` or similar). If the requirements install replaced it, **stop**: see pitfall 1.

## Step 3 — Tests (Quickstart step 3)

Run `pytest tests/` **exactly as documented first** and save the output. If it fails because of a known platform issue (see [Known issues](#known-issues)), re-run with the narrowest workaround (for example, `--ignore` on the specific files) and save that output too. Report both results (`N passed, M failed, K skipped`).

```
pytest tests/ 2>&1 | tee data/protocol_results/gemma_hardware/<run-id>/step3-pytest.txt
```

## Step 4 — Protocol run (Quickstart step 6)

Use **both** output flags, so nothing is written into the tracked `data/` directory:

```
# Linux/CUDA
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/run_protocol_gemma.py --backend cuda \
    --results-dir data/protocol_results/gemma_hardware/<run-id>/results_gemma \
    --output-dir  data/protocol_results/gemma_hardware/<run-id> \
    2>&1 | tee data/protocol_results/gemma_hardware/<run-id>/step6-run_protocol_gemma.txt

# macOS/MLX
python scripts/run_protocol_gemma.py \
    --results-dir data/protocol_results/gemma_hardware/<run-id>/results_gemma \
    --output-dir  data/protocol_results/gemma_hardware/<run-id> \
    2>&1 | tee data/protocol_results/gemma_hardware/<run-id>/step6-run_protocol_gemma.txt
```

- `--results-dir` receives the raw per-firm CSVs and `manifest.json`.
- `--output-dir` (added in [#31](../../pull/31)) receives the four derived files: `gemma_200runs_2temps_combined.csv`, `gemma_sentiment_regressions.csv`, `gemma_tstat_distribution_temp00.pdf` and `gemma_tstat_distribution_temp15.pdf`.
- If your code predates #31 (no `--output-dir`), merge `origin/main` into it first if you are allowed to. If not, run `git status data/` after step 6, copy the modified files into the run directory, and then run `git checkout -- data/`.
- The run can be resumed per firm. If a scheduler's wall-clock limit cuts it off, resubmit step 6 alone with the same flags, and note that the partly done firm gets redone.
- After the first few firms, post a **progress comment** with the per-firm time and the projected total. Post a separate comment for each finding as it comes up; don't save them for the END comment.

Keep a `timeline.txt` with ISO 8601 UTC timestamps for: start, end of step 2, end of step 3, start and end of step 6, and any stop, resubmit or failure.

## Run directory contents

When step 6 finishes (or the run is stopped), `data/protocol_results/gemma_hardware/<run-id>/` should contain:

| File | What it holds | In the results PR? |
|---|---|---|
| `README.md` | Summary of the run; see the [template](#run-directory-readmemd-template) | yes |
| `hardware.json` | Machine specs, collected **on the machine that ran step 6** (see [below](#hardwarejson)) | yes |
| `PROMPT.md` | The prompt or instructions that launched the agent | yes |
| `pip-freeze.txt` (or lock file) | Exact package versions from step 2 | yes |
| `step2-*.txt`, `step3-*.txt`, `step6-*.txt` | Step logs | yes |
| `timeline.txt` | Wall-clock timestamps | yes |
| `job.sbatch` / `run_steps.sh` | The script that was run, if there was one | yes |
| `gemma_200runs_2temps_combined.csv` | Combined output (from `--output-dir`) | yes |
| `gemma_sentiment_regressions.csv` | Regression table (from `--output-dir`) | yes |
| `gemma_tstat_distribution_temp00.pdf`, `..._temp15.pdf` | t-stat figures (from `--output-dir`) | yes |
| `manifest.json` | Copied from `results_gemma/`: git commit, versions, model revision, device, seed | yes |
| `results_gemma/*.csv` | Raw per-firm outputs | **no**, provenance branch only |
| `attempt<N>-*/` | Archived partial outputs from failed or stopped attempts | only small logs, no raw CSVs |

### `hardware.json`

There is no fixed schema, but include at least: `run_id`, `hostname`, `git_branch`, `git_commit`, `os`, `kernel`/`macos_version`, `cpu`, `ram_gb`, `python`, and either `gpus` (name, memory, compute capability, driver, CUDA version) or the Apple chip (model, CPU/GPU core counts, unified memory). Add scheduler fields (`slurm_job_id`, `partition`, `gres`) if they apply. Useful sources:

```
# Linux/CUDA
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
lscpu; free -g; uname -a; cat /etc/os-release
# macOS
system_profiler SPHardwareDataType SPDisplaysDataType; sw_vers; sysctl -n machdep.cpu.brand_string
# both
python -V; git rev-parse HEAD; git rev-parse --abbrev-ref HEAD
```

### Run directory `README.md` template

```markdown
# <run-id>

- **Status:** complete | stopped (reason) | blocked (reason) | skipped
- **Code:** `<branch>` @ `<sha>`, no local changes (or: list the approved changes, with links)
- **Machine:** <one line; details in hardware.json>
- **Supersedes / superseded by:** <run-ids, or n/a>
- **Reporting thread:** PR #33 (link to this run's START and END comments)

## Steps

| Step | Outcome |
|---|---|
| 2 install | <ok; versions of torch / mlx; any environment fixes> |
| 3 `pytest tests/` | <N passed, M failed, K skipped; workaround used, if any> |
| 6 `run_protocol_gemma.py` | <firms ok/failed, exit code, wall clock, mean/min/max s per firm, peak memory> |

## Results

- T=0: <number of firms with a single unique answer across runs>
- T=1.5: <number of firms with a single unique answer; mean and max unique answers per firm>
- Regressions: <mean coefficient and SD by temperature; n firms with return data>

## Comparisons

<Share of raw outputs identical to: the paper's `data/`, other runs on this machine, other machines on the same commit. Name each comparison run by its run-id and commit.>

## Findings

<Each issue found, with a link to the comment/issue/PR where it was reported, and whether it was fixed, worked around in the environment, or left open.>
```

## Step 5 — Open a results PR

The raw outputs go to the provenance branch, and the curated copy goes to `main` through a small PR.

```
# a) Provenance: everything, including the raw per-firm CSVs
#    (results_gemma/ is in .gitignore, hence -f)
git switch -c run/<run-id>                  # or reuse your existing run branch
git add -f data/protocol_results/gemma_hardware/<run-id>
git commit -m "Record run <run-id>"
git push -u origin run/<run-id>

# b) Curated copy for main: a new branch off current main, without any results_gemma/
git fetch origin main
git switch -c results/<run-id> origin/main
git checkout run/<run-id> -- data/protocol_results/gemma_hardware/<run-id>
git rm -r --cached --quiet --ignore-unmatch ":(glob)data/protocol_results/gemma_hardware/<run-id>/**/results_gemma/**"
git status --short          # check: no results_gemma/ file is staged, nothing outside data/protocol_results/gemma_hardware/<run-id>/
git commit -m "results: <run-id>"
git push -u origin results/<run-id>
gh pr create --base main --title "results: <run-id>" --body "<summary from the run README; link to the END comment and to branch run/<run-id>>"
```

- Each run's PR touches only `data/protocol_results/gemma_hardware/<run-id>/`, so PRs from different machines don't collide and can be merged in any order. A maintainer merges them; don't merge your own.
- If a run finished before this convention existed, there is no need to re-run it. Package the files already archived on its `run/<run-id>` branch the same way.

## Step 6 — END comment

```markdown
**END** `<run-id>`: <complete | stopped | blocked, needs a decision | skipped>, <no code changed | approved changes: ...>

- Code: `<branch>` @ `<sha>`. Records: `data/protocol_results/gemma_hardware/<run-id>/` on branch `run/<run-id>` @ `<sha>`. Results PR: #<n>.
- Hardware: <one line>
- Step 2: <versions; environment fixes>
- Step 3: <result as documented; result with workaround>
- Step 6: <firms ok/failed, exit code, wall clock, s/firm mean/min/max, peak memory>
- Outputs: <T=0 and T=1.5 unique-answer summary; regression coefficients>
- Comparisons: <against the paper and against other runs on the same commit>
- Findings: <links>

— <person> + Claude (<model>) on <hostname>
```

Stopping a run (because the code changed, or on request): cancel the running and queued jobs, archive the partial outputs under `data/protocol_results/gemma_hardware/<run-id>/attempt<N>-<job>/`, push to `run/<run-id>`, post an END comment with status `stopped` that names the run that supersedes it, and only then START the new run ID.

## Known issues

As of 2026-11-12 (PR #25/#28). Check the reporting thread (PR #33) for newer ones, and add to this list in your results PR if you find more.

| # | Platform | Symptom | Handling |
|---|---|---|---|
| 1 | Linux, old `pip` (e.g. 23.1 bundled with Python 3.11.4) | Installing `torch` from the PyTorch index fails on `typing-extensions`; the requirements install then quietly pulls a **different torch from PyPI** (wrong CUDA, no kernels for older GPUs) | `python -m pip install --upgrade pip` before installing torch, and stop if torch was replaced |
| 2 | Linux/CUDA | `torchvision` from PyPI was built for a different CUDA version than `torch` (`Detected that PyTorch and torchvision were compiled with different CUDA major versions`) | Install `torch torchvision` together from the same `--index-url` |
| 3 | Linux | `pytest tests/` errors at collection: `tests/test_gemma_cache.py` and `tests/test_gemma_nexttoken.py` import `mlx` before their skip guard | Report it, then re-run with `--ignore` on those two files |
| 4 | Linux/CUDA | `tests/test_cli.py::test_gemma_cli_recomputes_total_per_firm_with_n_runs` fails (it mocks the MLX path, but `--backend auto` picks CUDA) and loads the real model (~4.5 min) | Known failure; report it |
| 5 | Pre-Ampere GPUs (compute capability < 8.0: P100, V100, T4, RTX 20xx) | CUDA OOM during prefill on every firm: there is no flash/memory-efficient SDPA kernel for bf16, so attention falls back to the full L×L math kernel | **Not supported.** Skip these machines |
| 6 | CUDA, code before PR #28 | ~10–20x slower than MLX per firm (no KV-cache reuse), and T=1.5 samples with the checkpoint's `top_k`/`top_p` | Use code that includes PR #28 |
| 7 | CUDA, 12 GB cards, PR #28 before `37c1fa3` | OOM on the longest excerpts (e.g. GIS, 27.7k tokens) during one-pass prefill | Use `37c1fa3` or later (chunked prefill) |
| 8 | Code before #31 | Step 6 overwrites tracked files in `data/` | Use `--output-dir`, or the `git status data/` workaround above |

Measured reference times for the full protocol (100 firms × 2 temperatures × 200 runs), on PR #28 code: M4 Max, MLX ≈ 50 min; RTX 6000 Ada (48GB), 4-bit ≈ 3h20m (`618f703`); A40, 4-bit ≈ 5h30m (`618f703`); 2x RTX 3060 (12GB), 4-bit, chunked prefill ≈ 5h45m (`37c1fa3`). Use these to judge whether a run is unexpectedly slow.
