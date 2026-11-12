#!/bin/bash -l
#SBATCH --cluster=bioslurm
#SBATCH --partition=gpu
#SBATCH --job-name=gemma-A6000
#SBATCH --nodelist=cbsugpu10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:A6000:1,scratch:250
#SBATCH --time=24:00:00
#SBATCH --output=/home/lv39/Workspace/Github/llm-randomness-runs/cbsugpu10-A6000-gemma-2026-11-12T1418/results_hardware/cbsugpu10-A6000-gemma-2026-11-12T1418/slurm-%j.out
#
# Gemma CUDA leg of the PR #25 consolidated test plan, on branch
# cuda-kv-cache-align (PR #28): README Quickstart steps 2, 3, 6 only, NO code changes. Run id: cbsugpu10-A6000-gemma-2026-11-12T1418
#
# Steps to run can be limited with STEPS (default "2 3 6"), e.g. to resume a
# step-6 run that hit the 24h wall clock (gemma.py resumes pending firms):
#   sbatch --export=ALL,STEPS=6 /home/lv39/Workspace/Github/llm-randomness-runs/cbsugpu10-A6000-gemma-2026-11-12T1418/results_hardware/cbsugpu10-A6000-gemma-2026-11-12T1418/job.sbatch
set -uo pipefail

export RUN_ID=cbsugpu10-A6000-gemma-2026-11-12T1418
WT=/home/lv39/Workspace/Github/llm-randomness-runs/cbsugpu10-A6000-gemma-2026-11-12T1418
RUNDIR=$WT/results_hardware/$RUN_ID   # HARDWARE-GEMMA-REPORTING.md layout
TORCH_INDEX=https://download.pytorch.org/whl/cu128
TORCH_SPEC="torch"
BASE_PY=/home/lv39/miniconda3/bin/python3
STEPS=${STEPS:-"2 3 6"}

# Per-job node-local scratch: HF weight cache (~50GB full-precision checkpoint),
# pip cache, tmp. Deleted automatically at job end.
export HF_HOME=$SLURM_TMPDIR/hf
export PIP_CACHE_DIR=$SLURM_TMPDIR/pip
export TMPDIR=$SLURM_TMPDIR
export PYTHONUNBUFFERED=1

cd "$WT" || exit 99
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "$(ts) job=$SLURM_JOB_ID $*" | tee -a "$RUNDIR/timeline.txt"; }

mark "START host=$(hostname) steps='$STEPS' head=$(git rev-parse --short HEAD) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi > "$RUNDIR/nvidia-smi-$SLURM_JOB_ID.txt" 2>&1

# ---- Step 2: fresh venv + requirements (README Quickstart, CUDA variant) ----
if [[ " $STEPS " == *" 2 "* ]]; then
  mark "step2 begin"
  rm -rf .venv
  # Attempt 1 (job 36205) showed: the venv's bundled pip 23.1.2 fails to install
  # torch from the PyTorch index (typing-extensions metadata name mismatch ->
  # sdist -> flit_core not on that index), and the failure went unnoticed, so
  # requirements-cuda.txt pulled torch from PyPI instead (cu132, no sm_60).
  # Environment-only fixes: upgrade pip in the fresh venv; fail fast; verify the
  # CUDA-index torch survives the requirements install.
  (
    set -ex
    "$BASE_PY" -m venv .venv
    source .venv/bin/activate
    python --version
    python -m pip install --upgrade pip
    # PR #25 instructions (comment 6800038098): torch AND torchvision from the same index
    pip install $TORCH_SPEC torchvision --index-url "$TORCH_INDEX"
    python -c "import torch; print('TORCH_AFTER_INDEX_INSTALL', torch.__version__)"
    pip install -r requirements.txt -r requirements-cuda.txt
    python -c "import torch; print('TORCH_AFTER_REQUIREMENTS', torch.__version__)"
  ) > "$RUNDIR/step2-pip-install.txt" 2>&1
  rc=$?; mark "step2 install rc=$rc"
  if [[ $rc -ne 0 ]]; then mark "ABORT step2 install failed"; exit 2; fi
  T1=$(awk '/^TORCH_AFTER_INDEX_INSTALL/{print $2}' "$RUNDIR/step2-pip-install.txt")
  T2=$(awk '/^TORCH_AFTER_REQUIREMENTS/{print $2}' "$RUNDIR/step2-pip-install.txt")
  mark "step2 torch index-install=$T1 after-requirements=$T2"
  if [[ "$T1" != "$T2" || "$T2" != *"+cu128" ]]; then
    mark "ABORT torch was replaced or is not the +cu128 build"; exit 3
  fi
  source .venv/bin/activate
  # Known env issue reported on PR #25 (cv-ai leg): PyPI torchvision built for a
  # different CUDA major than torch. Environment-only fix, no code change.
  if ! python -c "import torchvision" > "$RUNDIR/step2-torchvision-check.txt" 2>&1; then
    TV=$(pip show torchvision 2>/dev/null | awk '/^Version:/{print $2}' | cut -d+ -f1)
    {
      echo "torchvision import failed (see above); reinstalling torchvision==$TV from $TORCH_INDEX"
      pip install --force-reinstall --no-deps "torchvision==$TV" --index-url "$TORCH_INDEX"
      python -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__)"
    } >> "$RUNDIR/step2-torchvision-check.txt" 2>&1
    mark "step2 torchvision env fix applied rc=$?"
  else
    mark "step2 torchvision import OK"
  fi
  pip freeze > "$RUNDIR/pip-freeze.txt"
else
  source .venv/bin/activate
fi

HWJ="$RUNDIR/hardware.json"
[[ " $STEPS " == *" 2 "* ]] || HWJ="$RUNDIR/hardware-$SLURM_JOB_ID.json"   # continuation jobs keep the original
python "$RUNDIR/collect_hardware.py" > "$HWJ" 2> "$RUNDIR/hardware-stderr.txt"
mark "$(basename "$HWJ") written rc=$?"

# ---- Step 3: pytest tests/ ----
if [[ " $STEPS " == *" 3 "* ]]; then
  mark "step3 begin (pytest tests/ verbatim)"
  pytest tests/ > "$RUNDIR/step3-pytest.txt" 2>&1
  rc=$?; mark "step3 pytest rc=$rc"
  if [[ $rc -ne 0 ]]; then
    # Known on PR #25: two MLX test files import mlx before importorskip.
    mark "step3 rerun ignoring MLX-only test files"
    pytest tests/ --ignore=tests/test_gemma_cache.py --ignore=tests/test_gemma_nexttoken.py \
      > "$RUNDIR/step3-pytest-ignore-mlx.txt" 2>&1
    mark "step3 pytest(--ignore mlx) rc=$?"
  fi
fi

# ---- Step 6: Gemma protocol, CUDA backend ----
if [[ " $STEPS " == *" 6 "* ]]; then
  mark "step6 begin"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python scripts/run_protocol_gemma.py --backend cuda --results-dir "$RUNDIR/results_gemma" \
    >> "$RUNDIR/step6-run_protocol_gemma.txt" 2>&1
  mark "step6 rc=$?"
  # Code predates #31 (--output-dir): derived files land in tracked data/.
  # Per HARDWARE-GEMMA-REPORTING.md: copy them into the run dir, restore data/.
  for f in $(git status --porcelain -- data/ | awk '{print $2}'); do cp "$f" "$RUNDIR/"; done
  git checkout -- data/
  [[ -f "$RUNDIR/results_gemma/manifest.json" ]] && cp "$RUNDIR/results_gemma/manifest.json" "$RUNDIR/"
  mark "step6 data/ outputs copied to run dir, data/ restored; manifest.json copied"
fi

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv >> "$RUNDIR/nvidia-smi-$SLURM_JOB_ID.txt" 2>&1
mark "END"
