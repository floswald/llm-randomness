"""The protocol data behind the published paper figures, shipped in data/protocol_results/.

  protocol_results_deepseek_v4pro_sentiment/   DeepSeek, one CSV per firm
  protocol_results_gpt56luna_sentiment/        OpenAI GPT, one CSV per firm (the folder was
                                               once named "...gpt56sol..."; the data is
                                               gpt-5.6-luna, the model cited in the paper)
  gemma_hardware/<run-id>/                     Gemma runs on different machines; each holds
                                               gemma_200runs_2temps_combined.csv
  gemma_hardware/REFERENCE_RUN                 names the run the exhibits read --
                                               PROTOCOL_GEMMA_DIR; the deposit names the M1 Pro
                                               run behind the paper's Gemma figure

Local `results_*` dirs hold model runs in progress; `scripts/promote_labels.py` copies
a finished run into data/protocol_results/. Use load_results() to read
either layout: a folder of per-firm CSVs or a Gemma run folder with its combined CSV.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_DATA_ROOT = ROOT / "data" / "protocol_results"

PROTOCOL_DEEPSEEK_DIR = PROTOCOL_DATA_ROOT / "protocol_results_deepseek_v4pro_sentiment"
PROTOCOL_GPT_DIR = PROTOCOL_DATA_ROOT / "protocol_results_gpt56luna_sentiment"
GEMMA_HARDWARE_DIR = PROTOCOL_DATA_ROOT / "gemma_hardware"
# The Gemma run the exhibits read. `make labels-local` points this file at the new run.
GEMMA_REFERENCE_FILE = GEMMA_HARDWARE_DIR / "REFERENCE_RUN"
GEMMA_REFERENCE_RUN = (GEMMA_REFERENCE_FILE.read_text().strip() if GEMMA_REFERENCE_FILE.exists()
                       else "PTL11077-M1Pro10c-gemma-2026-11-13")
PROTOCOL_GEMMA_DIR = GEMMA_HARDWARE_DIR / GEMMA_REFERENCE_RUN
GEMMA_COMBINED_CSV = "gemma_200runs_2temps_combined.csv"
GPT_MODEL_ID = "gpt-5.6-luna"


def load_results(path: Path) -> pd.DataFrame:
    """All result rows under `path`: a Gemma run folder (its combined CSV), a folder of
    per-firm CSVs (unfinished *.tmp.csv excluded), or a single CSV file."""
    path = Path(path)
    if path.is_file():
        return pd.read_csv(path)
    if (path / GEMMA_COMBINED_CSV).exists():
        return pd.read_csv(path / GEMMA_COMBINED_CSV)
    csv_files = sorted(p for p in path.glob("*.csv") if not p.name.endswith(".tmp.csv"))
    if not csv_files:
        raise FileNotFoundError(f"no result CSVs in {path}")
    return pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
