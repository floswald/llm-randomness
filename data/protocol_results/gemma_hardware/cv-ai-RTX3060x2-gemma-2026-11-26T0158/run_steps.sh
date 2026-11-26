#!/usr/bin/env bash
# Post-reorg check (PR #53): CUDA weights download + Gemma CUDA protocol + crosscheck, per README "Gemma on NVIDIA GPUs".
# .venv built fresh beforehand with `uv sync --extra cuda` (uv.lock). Skips promote_labels.py and the MLX-only
# steps of `make labels-local` (next_token_topk.py, sentence_variants.py are Apple Silicon only).
set -u
R="$(cd "$(dirname "$0")" && pwd)"; RID="$(basename "$R")"
cd "$R/../../../.."
T="$R/timeline.txt"; ts() { echo "$(date -u +%FT%TZ) $*" >> "$T"; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
ts "start (branch $(git rev-parse --abbrev-ref HEAD) commit $(git rev-parse HEAD); dirty: $(git status --short --untracked-files=no | wc -l) files)"
uv pip freeze > "$R/pip-freeze.txt"
uv run --locked python scripts/download_models.py --with-cuda > "$R/step-download_models.txt" 2>&1; rc=$?
ts "end download_models --with-cuda (exit=$rc)"; [ $rc -eq 0 ] || exit 1
/usr/bin/time -v .venv/bin/python scripts/run_protocol_gemma.py --results-dir results_gemma \
  --output-dir "data/protocol_results/gemma_hardware/$RID" > "$R/step-run_protocol_gemma.txt" 2>&1; rc=$?
ts "end run_protocol_gemma (exit=$rc)"; [ $rc -eq 0 ] || exit 1
.venv/bin/python scripts/crosscheck_gemma.py > "$R/step-crosscheck_gemma.txt" 2>&1; rc=$?
ts "end crosscheck_gemma (exit=$rc)"
