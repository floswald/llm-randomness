#!/usr/bin/env bash
# Quickstart steps 2, 3, 6 (Linux/CUDA) per HARDWARE-GEMMA-REPORTING.md; logs go next to this script.
set -u
R="$(cd "$(dirname "$0")" && pwd)"
RID="$(basename "$R")"
cd "$R/../.."
T="$R/timeline.txt"
ts() { echo "$(date -u +%FT%TZ) $*" >> "$T"; }
ts "start (commit $(git rev-parse HEAD); dirty: $(git status --short --untracked-files=no | wc -l) files)"

# Step 2: fresh venv
( set -x; rm -rf .venv && python3 -m venv .venv && . .venv/bin/activate \
  && python -m pip install --upgrade pip \
  && pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 \
  && python -c "import torch,torchvision;print('BEFORE torch',torch.__version__,'torchvision',torchvision.__version__,'cuda',torch.version.cuda)" \
  && pip install -r requirements.txt -r requirements-cuda.txt \
  && python -c "import torch,torchvision;print('AFTER torch',torch.__version__,'torchvision',torchvision.__version__,'cuda',torch.version.cuda,'devices',torch.cuda.device_count())" ) \
  > "$R/step2-install.txt" 2>&1; rc=$?; echo "exit=$rc" >> "$R/step2-install.txt"
ts "end step 2 (exit=$rc)"
[ $rc -eq 0 ] || { ts "STOP: step 2 failed"; exit 1; }
. .venv/bin/activate
pip freeze > "$R/pip-freeze.txt"
case "$(python -c 'import torch;print(torch.__version__)')" in
  *+cu128) ;;
  *) ts "STOP: torch was replaced (known issue 1)"; exit 1 ;;
esac

# Step 3: as documented
( set -x; pytest tests/ ) > "$R/step3-pytest.txt" 2>&1; rc=$?; echo "exit=$rc" >> "$R/step3-pytest.txt"
ts "end step 3 (exit=$rc)"
if [ $rc -ne 0 ]; then
  ( set -x; pytest tests/ --ignore=tests/test_gemma_cache.py --ignore=tests/test_gemma_nexttoken.py ) \
    > "$R/step3-pytest-ignore-mlx.txt" 2>&1; rc=$?; echo "exit=$rc" >> "$R/step3-pytest-ignore-mlx.txt"
  ts "end step 3 with --ignore on MLX test files (exit=$rc)"
fi

# Step 6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1  # per-firm progress visible in step6 log (env only, no code change)
ts "start step 6"
( set -x; /usr/bin/time -v python scripts/run_protocol_gemma.py --backend cuda \
    --results-dir "results_hardware/$RID/results_gemma" \
    --output-dir  "results_hardware/$RID" ) \
  > "$R/step6-run_protocol_gemma.txt" 2>&1; rc=$?; echo "exit=$rc" >> "$R/step6-run_protocol_gemma.txt"
ts "end step 6 (exit=$rc)"
cp -p "$R/results_gemma/manifest.json" "$R/manifest.json" 2>/dev/null
git status --short data/ >> "$T"
