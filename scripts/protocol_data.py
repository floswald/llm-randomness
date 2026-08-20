"""Canonical location of the protocol data behind the published paper figures --
shared Google Drive folder, not the local protocol_* dirs in the repo root (those
are just ad-hoc local copies and may not match, e.g. the GPT model tier mismatch
found in issue #6). Local `results_*` dirs are separate, local rerun attempts.
"""
from pathlib import Path

PROTOCOL_DATA_ROOT = Path(
    "/Users/floswald/Library/CloudStorage/GoogleDrive-florian.oswald@gmail.com/"
    ".shortcut-targets-by-id/1oiGLIJjjyyvQ3JwfvJxKXBapUDdeYL8t/"
    "llm_randomness_replication/results"
)

PROTOCOL_DEEPSEEK_DIR = PROTOCOL_DATA_ROOT / "protocol_results_deepseek_v4pro_sentiment"
PROTOCOL_GEMMA_DIR = PROTOCOL_DATA_ROOT / "protocol_results_gemma_sentiment"
PROTOCOL_GPT_DIR = PROTOCOL_DATA_ROOT / "protocol_results_gpt56luna_sentiment"   # renamed on Drive
    # from "...gpt56sol..." after the mislabel was flagged -- contents are gpt-5.6-luna,
    # the model cited in the paper text and behind gpt_56_luna_tstat_distribution.pdf.
GPT_MODEL_ID = "gpt-5.6-luna"
