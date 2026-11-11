#!/usr/bin/env bash
# Quickstart steps 2, 3, 6 (CUDA) for this run; logs go next to this script.
set -u
R="$(cd "$(dirname "$0")" && pwd)"
cd "$R/../.."
echo "commit $(git rev-parse HEAD)" > "$R/git-commit.txt"; git status --short >> "$R/git-commit.txt"

# Step 2
( set -x; rm -rf .venv && python3 -m venv .venv && . .venv/bin/activate \
  && pip install -q --upgrade pip \
  && pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 \
  && pip install -r requirements.txt -r requirements-cuda.txt \
  && python -c "import torch,torchvision;print('torch',torch.__version__,'torchvision',torchvision.__version__,'cuda',torch.version.cuda,torch.cuda.device_count())" ) \
  > "$R/step2-install.txt" 2>&1; echo "exit=$?" >> "$R/step2-install.txt"
. .venv/bin/activate
pip freeze > "$R/pip-freeze.txt"

# Step 3 (as documented, then with the two MLX-only files ignored)
( set -x; pytest tests/ ) > "$R/step3-pytest.txt" 2>&1; echo "exit=$?" >> "$R/step3-pytest.txt"
( set -x; pytest tests/ --ignore=tests/test_gemma_cache.py --ignore=tests/test_gemma_nexttoken.py ) \
  > "$R/step3-pytest-ignore-mlx.txt" 2>&1; echo "exit=$?" >> "$R/step3-pytest-ignore-mlx.txt"

# Step 6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
date -Iseconds > "$R/step6-start.txt"
( set -x; /usr/bin/time -v python scripts/run_protocol_gemma.py --backend cuda --results-dir "$R/results_gemma" ) \
  > "$R/step6-run.txt" 2>&1; echo "exit=$?" >> "$R/step6-run.txt"
date -Iseconds > "$R/step6-end.txt"
