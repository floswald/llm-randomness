"""Repository paths shared by the pipeline and the providers."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]          # src/llm_randomness -> repo root
DATA_DIR = REPO / "data"
MODELS_DIR = DATA_DIR / "models"                    # pinned model snapshots (gitignored), see models.py
SEC_DIR = DATA_DIR / "sec_filings"                  # filings + what is built from them; gitignored except EXCERPTS_DIR
# Item 1 + Item 1A excerpts, the input of the sentiment protocol. Shipped (the one
# tracked subfolder); scripts/build_10k_corpus.py rebuilds them byte for byte.
EXCERPTS_DIR = SEC_DIR / "item1_and_item1a_excerpts"
NO_EXCERPTS_HINT = ("The excerpts ship with the repository; to rebuild them, put the Zenodo SEC files in data/sec_filings/, "
                    "unpack them and run `python scripts/build_10k_corpus.py --skip-fetch` "
                    "(see README, 10-K corpus reproduction).")
