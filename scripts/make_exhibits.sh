#!/usr/bin/env bash
# Build the figures and tables from the deposits in data/, without make.
# Equivalent to `make exhibits`. Run from the project root:
#
#   ./scripts/make_exhibits.sh            # figures and tables
#   ./scripts/make_exhibits.sh figures    # figures only
#   ./scripts/make_exhibits.sh tables     # tables only

set -euo pipefail

# Run from the project root, whichever directory the script was called from
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Every step runs in the project's virtual environment, created by `uv sync`
PYTHON=.venv/bin/python
if [ ! -x "$PYTHON" ]; then
    echo "$PYTHON not found. Create the environment first: uv sync" >&2
    exit 1
fi

# Fixed timestamp in the PDF metadata, so re-running a figure leaves the file unchanged
export SOURCE_DATE_EPOCH=0

figures() {
    "$PYTHON" scripts/run_papers.py --skip-fetch
    "$PYTHON" scripts/reconstruct_gpt_plot.py
    "$PYTHON" scripts/reconstruct_original_deepseek_plot.py
    "$PYTHON" scripts/reconstruct_gemma_plot.py
    "$PYTHON" scripts/plot_next_token_topk.py
    "$PYTHON" scripts/plot_sentence_variants.py
}

tables() {
    "$PYTHON" scripts/variance_diagnostics.py
    "$PYTHON" scripts/label_instability.py
    "$PYTHON" scripts/build_variance_diagnostics_table.py
    "$PYTHON" scripts/hardware_summary_tables.py
    "$PYTHON" scripts/hardware_audit_table.py
    "$PYTHON" scripts/build_two_runs_table.py
}

case "${1:-exhibits}" in
    exhibits) figures; tables ;;
    figures)  figures ;;
    tables)   tables ;;
    *) echo "usage: ./scripts/make_exhibits.sh [exhibits|figures|tables]" >&2; exit 2 ;;
esac

echo "Done. Figures in figures/, tables in tables/."
