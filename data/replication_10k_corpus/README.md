# 10-K corpus replication package (code only)

Builds, from scratch, the corpus of **Item 1 (Business) + Item 1A (Risk Factors)**
excerpts used in the LLM decoding-instability study, and the **token-size filter** that
selects the shortest filings for the local generation runs.

This package contains **only code** (plus the firm-list seed). It ships no corpus — you
run the notebook to produce it. Everything is driven by one notebook,
**`reproduce_corpus.ipynb`**: open it and *Run All*.

## What it produces (all created under `data/` when you run it)

| Output | What it is |
|---|---|
| `item1_and_item1a_excerpts/` | one `.txt` per firm: combined Item 1 + Item 1A text of its latest 10-K |
| `item1_item1a_token_counts.csv` | per-firm `chars, qwen_tokens, gemma_tokens` |
| `item1_and_item1a_excerpts_smallest<N>/` (+ `.zip`) | the token-size subset (default: 50 shortest by `gemma_tokens`) |

## Requirements

```bash
pip install -r requirements.txt
```

Python 3.14 reference environment; pinned package versions are in `requirements.txt`.
`transformers` is used only for token counting, and it downloads two tokenizers
(small files, not model weights) at pinned revisions the first time.

Also budget for the fetch: **~500 live SEC EDGAR requests, ~2.3 GB of raw filings** into
`data/full_filings/`, and up to a few hours. EDGAR is public (no API key) but requires a
descriptive `User-Agent` — set yours at the top of `fetch_full_10k.py` before running.

## How to run

Open `reproduce_corpus.ipynb` and *Run All*. The cells execute the pipeline in order
(fetch → extract → count → filter). Adjust `SUBSET_N` in the config cell to change how
many of the smallest firms the filter selects.

## Layout

```
reproduce_corpus.ipynb     the single entry point (run this)
fetch_full_10k.py          step 1  fetch full 10-Ks from EDGAR  (validated)
extract_item1a.py          step 3  extract the Item 1A section   (validated)
extract_item1_item1a.py    step 4  prepend Item 1 -> the corpus  (validated; imports extract_item1a)
requirements.txt
README.md
data/
  sp500_constituents.csv     seed: the firm list (the one required input; not a corpus output)
```

The notebook contains the three simple mechanical steps (Item 1A presence flag, token
counting, subset selection) as plain functions, so there is nothing to install or edit
beyond the notebook and the three extraction modules above.

## Pipeline (what *Run All* does)

| # | Step | Runs | In → Out |
|---|------|------|----------|
| 1 | fetch full 10-Ks | `fetch_full_10k.py` | `sp500_constituents.csv` → `data/full_filings/`, `full_filings_manifest.csv` |
| 2 | flag Item 1A presence | notebook fn | manifest → `item1a_presence_check.csv` |
| 3 | extract Item 1A | `extract_item1a.py` | presence + manifest → `item1a_excerpts/`, log |
| 4a | token-count Item 1A | notebook fn | Item 1A excerpts → `item1a_token_counts.csv` |
| 4b | extract Item 1 + 1A | `extract_item1_item1a.py` | item1a log + manifest + counts → **`item1_and_item1a_excerpts/`** |
| 5 | token-count corpus | notebook fn | the corpus → **`item1_item1a_token_counts.csv`** |
| 6 | token-size filter | notebook fn | counts + corpus → `..._smallest<N>/` |

## Reproducibility notes

* **Deterministic re-fetch is not guaranteed.** Step 1 pulls whatever EDGAR currently
  serves as each firm's *latest* 10-K, so the exact set of filings depends on when you
  run this; running later can pick up newer filings.
* **Token counts are pinned.** `chars` is Unicode code points (not bytes); the Qwen and
  Gemma tokenizers are pinned by revision, so the counts are identical for every
  replicator running against the same excerpts. (Validated during development: the token
  counter reproduces the study's counts byte-for-byte.)
* **The extraction logic is the authors' original, unchanged.** `extract_item1a.py` and
  `extract_item1_item1a.py` carry the validated Item 1A / Item 1 boundary detection
  (cross-reference and table-of-contents filtering) developed during the corpus audit.
* **Two steps are lightweight reconstructions**, since their intermediate files were not
  archived: the Item 1A presence flag (step 2) and the token counts (steps 4a, 5). Both
  were checked against ground truth — the presence flag yields 497 eligible filings (the
  figure `extract_item1a.py` was built against), and the token counter reproduces the
  study's counts exactly.
* **SEC EDGAR** requires a descriptive `User-Agent` (SEC policy); it is set at the top of
  `fetch_full_10k.py`. EDGAR is public — no API key.
