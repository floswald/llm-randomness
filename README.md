# Randomness in LLMs Replication Package

This repository contains code and data for the paper [**Randomness in large language models: what researchers need to know (and report)**](https://arxiv.org/abs/2607.24372) by Guillaume Coqueret, Joan Llull, Florian Oswald, Christophe Pérignon, Christoph Scheuch and Lars Vilhuber.

- [ ] Fill in an overview paragraph. 

## Data Availability Statement

All data used in this project are publicly available. We provide part of the required data in this repo, while other parts need to be downloaded from a dedicated Zenodo repository: https://zenodo.org/deposit/24198290 (DOI reserved: `10.5281/zenodo.24198290`; **draft, not yet published**). We provide details below where each data set can be found. 

### Statement about Rights

- We certify that the authors of the manuscript have legitimate access to and permission to use the data used in this manuscript.
- We certify that the authors of the manuscript have documented permission to redistribute/publish the data contained within this replication package. 

### Data license

The data are distributed under a Creative Commons Attribution 4.0 (CC-BY 4.0) license. See LICENSE.txt for details.

- [ ] Clarify whether we can actually use such a permissive license.

### Details for each data source

#### Academic Journal Guide

The Chartered Association of Business Schools maintains a list of academic journals in business and management, the Academic Journal Guide (AJG). The 2024 edition covers 1,822 journals across 22 fields and grades each on a scale of 1, 2, 3, 4 and 4*, with 4* for journals of distinction. We use the AJG to select the journals for our analysis of LLM mentions in published articles (Part 1).

- Data source: Chartered Association of Business Schools
- URL: https://charteredabs.org/academic-journal-guide/academic-journal-guide-2024
- Access: free, registration required
- License: proprietary, all rights reserved
- Download method: manual
- Original data included: yes, as the columns `journal` and `ajg_rank` of `data/journals.xlsx`

- [ ] Clarify whether we are allowed to redistribute this data because it says "all rights reserved".
- [ ] Remove the `ft50` column and the scope option from the replication package because we don't use it anywhere. 

#### OpenAlex

OpenAlex is an open index of more than 300 million scholarly works, run by the nonprofit OurResearch. Each work record lists its authors, their affiliations, the publishing source, the publication date and the work's citation links. We use OpenAlex to resolve the ISSNs of the AJG journals and to fetch the titles and abstracts of the articles they published from 2020 to 2026.

OpenAlex is a live database: records are added and corrected over time, so a new run will not return exactly the same set of articles. The log of the run behind the paper is `data/run_papers_fetch_log_2026-11-17.txt`.

- Data source: OpenAlex API
- URL: https://help.openalex.org/api/
- Access: free; an API key (free registration) is required to page beyond 200 results per query
- License: CC0
- Download method: automatic
- Original data included: yes. The ISSNs are the column `issn` of `data/journals.xlsx`; the matched articles are in `data/llm_mentions_4.xlsx`.

#### S&P 500 Constituents

The S&P 500 index comprises roughly 500 large US companies listed on US exchanges. We take the list of constituents from the Wikipedia article "List of S&P 500 companies", which reports each firm's ticker, name, GICS sector and sub-industry, headquarters, date added to the index, SEC Central Index Key (CIK) and founding year. The list defines the firm universe for the SEC filings below; the CIK links each firm to its filings on EDGAR.

- Data source: Wikipedia
- URL: https://en.wikipedia.org/wiki/List_of_S%26P_500_companies
- Access: public
- License: CC BY-SA 4.0
- Download method: manual
- Original data included: yes, `data/replication_10k_corpus/data/sp500_constituents.csv`

#### SEC Annual Filings

US public companies file an annual report on Form 10-K with the Securities and Exchange Commission (SEC), which publishes it on its EDGAR system. Item 1 (Business) describes the firm's operations; Item 1A (Risk Factors) lists the risks management considers material. We use the combined Item 1 and Item 1A text of 100 S&P 500 firms as the input documents for the sentiment protocol.

- Data source: U.S. Securities and Exchange Commission, EDGAR
- URL: https://www.sec.gov/edgar/search/ (filings); https://data.sec.gov/submissions/ (filing metadata)
- Access: public, no registration
- License: public domain
- Download method: automatic
- Original data included: partly. The package ships the excerpts used in the analysis; the full filings are on Zenodo.

#### Yahoo Finance

Yahoo Finance provides daily stock prices. We compute each firm's calendar-2025 return (1 January 2025 to 31 December 2025) from dividend- and split-adjusted closing prices and regress it on the LLM's sentiment scores.

- Data source: Yahoo Finance, accessed through the Python package `yfinance`
- URL: https://finance.yahoo.com/
- Access: public, no registration
- License: Yahoo terms of service; personal, non-commercial use
- Download method: automatic
- Original data included: yes. `data/crosscheck/returns_2025.csv` holds the returns used by the cross-check and figure scripts; the daily prices from the reference run are on Zenodo.

- [ ] Just download the data once and put it into this repo. It makes no sense that the returns are fetched every time. 

#### Gemma LLM Weights

Gemma 4 is an open-weight LLM family released by Google. We run the 26B mixture-of-experts instruction-tuned model locally, in the 4-bit MLX conversion published by Unsloth on Hugging Face. 

Pinning the revision guarantees byte-identical weights for every download from Hugging Face. It does not protect against the third-party repository being renamed, gated or removed, so we archived the pinned snapshot is also on Zenodo. 

- Data source: Unsloth, via Hugging Face (`unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit`, revision `6b06e97d84a334c3ec934d61d4f5c80fb2b889d6`)
- URL: https://huggingface.co/unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit
- Access: public, no registration or cost
- License: [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
- Download method: automatic
- Original data included: yes

- [ ] Just use the deposited model from Zenodo in the code instead of downloading it from HF. 

### Dataset list

| Data source | File | Content | Format | Location |
|---|---|---|---|---|
| AJG, FT50, OpenAlex | `data/journals.xlsx` | 1,822 journals with AJG 2024 rating, ISSN and FT50 flag | Excel | Repository |
| OpenAlex | `data/llm_mentions_4.xlsx` | Articles in the 145 journals of scope `4` (AJG 4 and 4*), 2020-2026, matched to LLM mentions | Excel | Zenodo |
| S&P 500 constituents | `data/replication_10k_corpus/data/sp500_constituents.csv` | 503 tickers with CIK, sector, date added | CSV | Repository |
| SEC EDGAR | `item1_and_item1a_excerpts/<TICKER>.txt` | Item 1 and Item 1A text, one file per firm, 100 firms | Text (UTF-8) | Repository |
| SEC EDGAR | `full_filings/raw_html/`, `full_filings/text/` | Full fiscal-year-2025 10-Ks of the 100 firms | HTML, text | Zenodo |
| Yahoo Finance | `data/crosscheck/returns_2025.csv` | Calendar-2025 return per firm | CSV | Repository |
| Yahoo Finance | `yahoo_prices_raw.csv` | Daily adjusted prices per firm | CSV | Zenodo |
| Gemma weights | `gemma-4-26b-a4b-it-UD-MLX-4bit/` | Model weights | safetensors | Zenodo |

## Computational Requirements

### Software

Exact environment on the reference machine (below), `pip freeze` from the venv that produced the measurements in this README:

- macOS 15.7.7 (Darwin 24.6.0, Build 24G720)
- git 2.50.1 (Apple Git-155)
- Python 3.13.5
- annotated-doc 0.0.6
- annotated-types 0.8.0
- anyio 4.16.0
- beautifulsoup4 4.15.0
- certifi 2026.10.23
- cffi 2.1.1
- charset-normalizer 3.5.2
- click 8.5.1
- contourpy 1.4.0
- cryptography 50.0.2
- curl_cffi 0.17.0
- cycler 0.12.1
- datasets 5.2.0
- dill 0.4.1
- docstring_parser 0.18.0
- et_xmlfile 2.0.0
- fastapi 0.162.5
- filelock 4.2.10
- fonttools 4.68.0
- formulaic 1.2.2
- fsspec 2026.9.0
- h11 0.16.0
- hf-xet 1.8.0
- httpcore2 2.16.0
- httpx2 2.16.0
- huggingface_hub 2.4.0
- idna 3.20
- iniconfig 2.3.1
- interface_meta 2.0.1
- Jinja2 3.1.6
- jiter 0.19.0
- kiwisolver 1.5.1
- llguidance 1.9.1
- lxml 6.1.3
- markdown-it-py 4.3.0
- MarkupSafe 3.0.4
- matplotlib 3.11.2
- mdurl 0.1.2
- miniaudio 1.73
- mlx 0.32.4
- mlx-audio 0.6.5
- mlx-metal 0.32.4
- mlx-vlm 0.7.12
- multiprocess 0.70.19
- narwhals 2.28.0
- numpy 2.5.4
- openai 3.50.0
- opencv-python 5.0.0.93
- openpyxl 3.1.5
- opentelemetry-api 1.45.2
- packaging 26.3
- pandas 3.1.1
- patsy 1.0.3
- peewee 4.5.3
- pillow 13.0.0
- platformdirs 4.14.5
- pluggy 1.7.0
- protobuf 7.36.2
- pyarrow 26.0.1
- pycparser 3.12
- pydantic 2.14.3
- pydantic_core 2.50.4
- Pygments 2.21.0
- pyparsing 3.3.3
- pytest 9.2.0
- python-dateutil 4.0.0
- python-multipart 0.0.33
- pytz 2026.6
- PyYAML 6.0.3
- regex 2026.11.9
- requests 2.34.2
- rich 15.0.0
- safetensors 0.8.0
- scipy 1.18.1
- sentencepiece 0.2.3
- shellingham 1.5.4
- sniffio 1.3.1
- sounddevice 0.5.6
- soupsieve 4.1
- starlette 1.10.0
- statsmodels 0.15.0
- tokenizers 0.23.3
- tqdm 4.70.1
- transformers 5.22.2
- truststore 0.10.5
- typer 0.29.1
- typing-inspection 0.4.5
- typing_extensions 4.16.0
- tzdata 2026.6
- urllib3 2.8.0
- uvicorn 0.54.0
- websockets 17.4
- wrapt 2.6.0.dev1
- xxhash 4.1.0
- yfinance 1.8.0

On Linux/CUDA, the Gemma backend additionally needs `torch`, `torchvision` (installed first from the matching `cu1xx` index, not from this list) plus `bitsandbytes` and `accelerate` (see `requirements-cuda.txt`); not present on this (macOS/MLX) reference machine.

### Hardware

Reference system for the measurements below and throughout this README: **MacBook Pro, Apple M1 Pro chip (10-core: 8 performance + 2 efficiency), 32GB unified memory, macOS 15.7.7.**

- **Part 1** (`run_papers.py`): negligible compute — a few hundred to ~10,000 sequential HTTP calls to OpenAlex, no local model inference. 1–45 minutes wall-clock depending on `--scope` (see the `--scope` table under [List of Tables and Programs](#list-of-tables-and-programs) below).
- **Part 2, API-based scripts** (DeepSeek, OpenAI GPT): negligible local compute — inference happens on the provider's servers. Local requirements are just network + CPU to issue and record tens of thousands of sequential API calls; wall-clock time is dominated by API round-trips, not local hardware.
- **Part 2, Gemma (local)** — the only part of the package with significant hardware requirements:
  - **Disk:** ~15GB for the pinned MLX 4-bit weights (`unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit`), downloaded once to `~/.cache/huggingface/hub` on first run.
  - **Memory:** must hold a 26B-parameter (3.8B active, MoE) model at 4-bit in (unified) memory, comfortably on 32GB.
  - **Accelerator:** an Apple Silicon GPU via Metal/MLX (any arm64 Mac), or an NVIDIA GPU with ≥16GB for 4-bit via the CUDA backend.
  - **Time:** on the reference machine above, directly timed per-call against the pinned weights: ~42s one-time prefill + ~0.21s/subsequent call, extrapolating to **~3.5 hours** for the full protocol (100 firms × 2 temperatures × 200 runs = 400 generations/firm) — see [Running time (M1 Pro / 32GB)](#running-time-m1-pro--32gb) for the measurement and [HARDWARE-GEMMA-REPORTING.md](HARDWARE-GEMMA-REPORTING.md) for how this scales across other hardware (Apple M4, NVIDIA RTX3060/A40/A6000).

## List of Tables and Programs

| Part | Entry point | Figures in the paper | Needs |
|---|---|---|---|
| **1. LLM mentions in the academic literature** | `scripts/run_papers.py` | 1, A1, A2 | free OpenAlex API key (see [API keys](#api-keys)) |
| **2. Sentiment protocol: output variability** | `scripts/run_protocol_{deepseek,openai_gpt,gemma}.py` | Figure 3 left, Figure 2, Figure 3 right | API key (DeepSeek/OpenAI GPT), or a working Gemma-4 install (local) |

### Part 1 — LLM mentions in the academic literature

Measures how often individual large language models, and the generic vocabulary around them ("LLM", "generative AI", …), are **named in published research**, by journal and by year, using the [OpenAlex](https://openalex.org) catalogue.

```
python scripts/run_papers.py --scope 4
```

Journal coverage is set by `--scope`, the Academic Journal Guide rating: `ft50`, or `4*`, `4`, `3`, `2`, `1` (cumulative, so `4` means 4\* and 4).

| `--scope` | journals | API calls | runtime |
|---|---|---|---|
| `ft50` | 50 | ~280 | ~1 min |
| `4*` | 47 | ~250 | ~1 min |
| `4` | 145 | ~800 | ~5 min |
| `3` | 468 | ~2,650 | ~15 min |
| `1` | 1,822 | ~10,000 | ~45 min |

Counts verified against `data/journals.xlsx` as shipped (`tests/test_journals_scope.py`).

### Part 2 — Sentiment protocol: output variability

Measures how much a model's output varies across repeated, *identical* requests, and what that variation does to a downstream empirical result. Each model scores the sentiment of an annual-report excerpt for 100 firms, the call is repeated many times, one cross-sectional regression of 2025 stock returns on sentiment is run per repeat, and the distribution of the resulting t-statistics is plotted.

Three scripts cover three access modes:

| Script | Model | Conditions | Needs |
|---|---|---|---|
| `run_protocol_deepseek.py` | DeepSeek (API) | two — `temperature` omitted vs `0.0` | `DEEPSEEK_API_KEY`, paid |
| `run_protocol_openai_gpt.py` | OpenAI GPT (API) | one — no `temperature` parameter exposed | `OPENAI_API_KEY`, paid |
| `run_protocol_gemma.py` | Gemma, **run locally** | two — `temperature` `0.0` vs `1.5` | A working Gemma-4 installation |

```
export DEEPSEEK_API_KEY=...
python scripts/run_protocol_deepseek.py
```

Each script reads the filings shipped in `item1_and_item1a_excerpts/`. For full reproducibility, `scripts/build_10k_corpus.py` (see below) rebuilds that corpus from scratch via SEC EDGAR.

**The two API scripts make paid calls.** At the shipped settings that is 40,000 calls (DeepSeek) and 20,000 calls (OpenAI GPT), billed to your own account at your provider's per-token rate. Use `--n-runs` to shrink this for a smoke test — e.g. `--n-runs 1` — before committing to a full paid run.

All three scripts are resumable: each firm is written as it completes, so an interrupted run picks up where it stopped, and `--skip-regression` stops after generation + combine if you just want the raw outputs.

#### Model headline numbers

Parameter counts and vocabulary size for the two Gemma checkpoints were **confirmed against the local MLX weights** (`~/.cache/huggingface/hub`, summed tensor shapes / `config.json`); everything else is taken from the vendor's own technical report, or marked undisclosed where none exists. "Training compute" for the two rows that have a published token count is **not** a vendor figure — it's the standard `6 × active-params × tokens` back-of-envelope estimate, shown only as an order-of-magnitude sanity check.

| Model | Role here | Parameters | Vocab size | Training tokens | Training compute (FLOPs) |
|---|---|---|---|---|---|
| Gemma-2-2B-it (4-bit, MLX) | illustrative figures (`next_token_figure.py`-style demos, slides) | **2.6B** — confirmed from local weights | **256,000** — confirmed from local `config.json` | ~2T (Gemma 2 technical report) | ~3×10²² (estimated) |
| Gemma-4-26B-A4B-it (4-bit, MLX) | Part 2 protocol, local, Figure 3 (right) | **25.2B total / 3.8B active** — confirmed from local weights + Google's model card | **262,144** — confirmed from local `config.json` | not disclosed | not estimable (tokens undisclosed) |
| DeepSeek-V4-Pro (API) | Part 2 protocol, Figure 3 (left) | 1.6T total / 49B active (DeepSeek technical report) | ~128K (129,280 incl. special tokens) | ~33T | ~1×10²⁵ (estimated) |
| GPT-5.6-luna (API) | Part 2 protocol, Figure 2 | not disclosed | not disclosed | not disclosed | not disclosed |

Notes:
- "Confirmed from local weights" means: the pinned revision in this repo's code (`gemma.py`, `gemma_nexttoken.py`) was downloaded, and parameter/vocab figures were cross-checked against its actual `config.json` and `.safetensors.index.json` — not just quoted from a release blog post.
- DeepSeek and OpenAI do not ship local weights for these models, so their numbers come entirely from published technical reports (DeepSeek) or are simply unpublished (OpenAI) — treat any parameter-count figure you see for GPT-5.6 elsewhere online as unverified speculation, not vendor-confirmed.
- The compute estimate uses *active* params for the MoE models (Gemma-4, DeepSeek-V4), since that's what's actually multiplied against each training token; total-param figures (25.2B, 1.6T) describe storage/capacity, not training FLOPs.

---

## Instructions for Replicators


### Package Contents

```
src/llm_randomness/                  installable package
  papers/
    market_share.py                  model catalogue (212 models, 40 providers), umbrella
                                     terms, open/closed-weight classification, study window
    fetch.py                         harvesting engine: journal resolution, local matching,
                                     false-positive QA, resumable workbook persistence
  filings/
    fetch_full_10k.py                fetch full 10-Ks from SEC EDGAR
    extract_item1a.py                extract the Item 1A (Risk Factors) section
    extract_item1_item1a.py          prepend Item 1 (Business) -> the corpus
  providers/                         Part 2 protocol logic, one module per provider --
                                     kept separate rather than unified: digitize_sentiment,
                                     resumability semantics, and regression signatures
                                     genuinely differ across providers (see each module's
                                     own docstring)
    deepseek.py                      two temperature conditions -> Figure 3 (left)
    openai_gpt.py                    single condition, no temperature exposed -> Figure 2
    gemma.py + gemma_cache.py        local via MLX, two temperatures -> Figure 3 (right)
    gemma_nexttoken.py               illustrative, not part of the paper: one forward pass,
                                     per-position next-token probability vectors

scripts/                             CLI entry points
  run_papers.py                      Part 1
  run_protocol_deepseek.py           Part 2, DeepSeek
  run_protocol_openai_gpt.py         Part 2, OpenAI GPT
  run_protocol_gemma.py              Part 2, Gemma (local)
  next_token_figure.py               illustrative next-token diagram / top-5 predictions
  build_10k_corpus.py                rebuild the 10-K excerpt corpus from scratch (optional)
  protocol_data.py                   shared config: canonical path to the paper's own protocol
                                     data -- not a CLI script, imported by the ones below
  plot_style.py                      shared new-palette plotting constants/helpers -- not a
                                     CLI script, imported by the reconstruct_*.py scripts
  crosscheck_deepseek.py             cross-check a local rerun against the paper's data
  crosscheck_gemma.py                same, for Gemma (partial local data -- see below)
  reconstruct_original_deepseek_plot.py   regenerate Figure 3 (left) in the new palette
  reconstruct_gpt_plot.py            regenerate Figure 2 in the new palette
  reconstruct_gemma_plot.py          regenerate Figure 3 (right) in the new palette
  replot_new_palette.py              earlier density+KDE-style regen (superseded by the
                                     reconstruct_*.py scripts above for slide use -- kept
                                     since it reflects the shipped provider modules' own
                                     plot_tstat_distribution, which the reconstruct_*.py
                                     scripts deliberately do NOT match, see below)
  label_instability.py               counting exercise: how many firms change label across
                                     repeated runs (see below)

notebooks/                           original notebooks -- historical reference, not maintained
data/journals.xlsx                   1,822 journals with AJG 2024 ratings, ISSNs, FT50 flags
data/replication_10k_corpus/         10-K corpus pipeline's data seed + its own README
item1_and_item1a_excerpts/           Item 1 and Item 1A excerpts, one file per firm, 100 firms
tests/                               pytest suite -- see Running tests below
requirements.txt
```

Running the scripts creates `data/llm_mentions_<scope>.xlsx`, `results_deepseek/`, `results_openai/`, `results_gemma/`, and a `figures/` folder. None of these are distributed here — they are produced by the code.
The value `<scope>` in the first file is user specified. In the baseline analysis in the paper, `SCOPE = "4"`.

The cross-checking/regeneration scripts described in [Cross-checking against the paper's data](#cross-checking-against-the-papers-data-and-regenerating-figures-in-a-new-palette) additionally create `data/crosscheck/` and `figures/` — also not distributed here.

### Installation

Python 3.10+ and:

```
python3 -m venv .venv && source .venv/bin/activate   # or your preferred venv/conda/pyenv equivalent
pip install -r requirements.txt
```

`mlx`/`mlx-vlm`/`huggingface_hub` (Gemma only) install automatically on Apple Silicon macOS and are silently skipped everywhere else — see [Running Gemma locally](#running-gemma-locally).

### Running tests

```
pytest tests/
```

The suite is offline and free by default (network/paid-API/MLX-marked tests are deselected automatically — see `tests/conftest.py`). Covers the papers-matching logic, journal-scope cumulativity, 10-K extraction heuristics, and all three providers' sentiment digitization, resumability, mocked-payload request shape, and regression code.

### API keys

**Part 1 needs a free OpenAlex API key.** OpenAlex is free and open, but as of late 2026 it requires a key to page past the first 200 results of any query (`cursor=` paging returns `401 Unauthorized` without one) — and most journals in scope have far more than 200 matching works over 2020-2026, so Part 1 silently truncates per-journal totals without a key. Get one in under a minute at [openalex.org/settings/api](https://openalex.org/settings/api) (no cost, no approval wait), then:

```
export OPENALEX_API_KEY=...
```

**Part 2 requires you to supply your own key, one per provider you run.** Set it as an environment variable — never paste a key into a script or notebook:

```
export DEEPSEEK_API_KEY=...
export OPENAI_API_KEY=...
```

- **DeepSeek** — [platform.deepseek.com/api_keys](https://platform.deepseek.com/api_keys)
- **OpenAI** — [platform.openai.com/api-keys](https://platform.openai.com/api-keys)

You only need the key for the script you intend to run; providers are independent. All bill per token, so **running Part 2 will charge your own account**: 40,000 calls for DeepSeek, 20,000 for OpenAI at the shipped settings. A key can also be passed directly with `--api-key` instead of the environment variable.

---

## Reproducing the paper's exhibits

Every exhibit can be reproduced two ways: **fast**, from the canonical protocol data already collected for the paper (seconds, no API cost, no local GPU), or **from scratch**, by re-running the model calls yourself. 

### Fast: regenerate the exhibit files from the canonical data

Requires `LLM_RANDOMNESS_PROTOCOL_DATA_ROOT` set to wherever the three `protocol_results_*` folders live (see `scripts/protocol_data.py`) and the cached returns file `data/crosscheck/returns_2025.csv` (ships in the repo). The `reconstruct_*.py` scripts drop any firm missing from that cache via inner join (no live fetch); `variance_diagnostics.py` fetches any missing firm from Yahoo Finance and extends the cache. 

| Exhibit | Script | Output | Runtime on Macbook Pro M1 |
|---|---|---|---|
| Figure 2 (OpenAI GPT) | `scripts/reconstruct_gpt_plot.py` | `figures/gpt_56_luna_tstat_distribution_reconstruction.pdf` | ~26s |
| Figure 3, left (DeepSeek) | `scripts/reconstruct_original_deepseek_plot.py` | `figures/deepseek_v4_pro_tstat_distribution_dualaxis_reconstruction.pdf` | ~7s |
| Figure 3, right (Gemma) | `scripts/reconstruct_gemma_plot.py` | `figures/Gemma_4_tstat_distribution_reconstruction.pdf` | ~5s |
| Variance diagnostics table (referee #11/#13) | `scripts/variance_diagnostics.py` | `data/crosscheck/variance_diagnostics.csv`, `data/crosscheck/deepseek_temp0_distinct_values.csv` | ~20s |

**How to obtain all exhibits:**

```
export LLM_RANDOMNESS_PROTOCOL_DATA_ROOT=/path/to/protocol_results
python scripts/reconstruct_gpt_plot.py
python scripts/reconstruct_original_deepseek_plot.py
python scripts/reconstruct_gemma_plot.py
python scripts/variance_diagnostics.py
```

### From scratch: regenerate the raw model outputs, then the exhibit

These make real, billed API calls (DeepSeek, OpenAI) or run a 26B-parameter model locally (Gemma) — see [API keys](#api-keys) and [Running Gemma locally](#running-gemma-locally) below. Runtimes marked "measured" are from an actual timed run (see the relevant section); the API scripts' runtimes are **not yet measured end-to-end** — rough arithmetic from call count ÷ `MAX_WORKERS` concurrency at a typical ~1–2s/call API latency.

| Exhibit | Script | Platform | Runtime (rough, unless noted) |
|---|---|---|---|
| Figure 2 (OpenAI GPT) | `scripts/run_protocol_openai_gpt.py` | any (API) | ~1.5–2.5h for the full 20,000-call run (`--n-runs 1` for a ~1min smoke test) |
| Figure 3, left (DeepSeek) | `scripts/run_protocol_deepseek.py` | any (API) | ~3–4.5h for the full 40,000-call run (`--n-runs 1` for a smoke test) |
| Figure 3, right (Gemma) | `scripts/run_protocol_gemma.py` | macOS/Apple Silicon (`--backend mlx`, default there) or Linux/CUDA, bare-metal venv (`--backend cuda`) | **macOS, measured**: ~3.5h (see [Running time](#running-time-m1-pro--32gb)). **Linux/CUDA**: verified live on real hardware — see [Running Gemma locally](#running-gemma-locally) |

The `reconstruct_*.py` scripts and `variance_diagnostics.py` only ever read the canonical protocol data (`LLM_RANDOMNESS_PROTOCOL_DATA_ROOT`) — they have no flag to point at your own fresh `results_*` output instead. To compare your own rerun against the canonical data use `crosscheck_deepseek.py` / `crosscheck_gemma.py` (see [Cross-checking against the paper's data](#cross-checking-against-the-papers-data-and-regenerating-figures-in-a-new-palette) below); there is no equivalent crosscheck script for GPT.

### Quickstart for full run on MacOS

> We show only MacOS quickstart because the alternative CUDA setup is more involved. We show a comprehensive benchmark across Mac (MLX) and CUDA below.

```
# 1. clone + enter repo
git clone git@github.com:floswald/llm-randomness.git
cd llm-randomness

# 2. Python env
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # mlx/mlx-vlm/huggingface_hub install automatically (Apple Silicon marker)

# 3. sanity check -- offline, free, no GPU/API needed
pytest tests/

# 4. Part 1 -- LLM mentions (OpenAlex, free key required for paging -- see API keys)
export OPENALEX_API_KEY=...
python scripts/run_papers.py --scope 4

# 5. Part 2 -- API providers (need your own keys, these bill your account --
#    run with --n-runs 1 first as a smoke test before committing to a full run)
export DEEPSEEK_API_KEY=...
export OPENAI_API_KEY=...
python scripts/run_protocol_deepseek.py
python scripts/run_protocol_openai_gpt.py

# 6. Part 2 -- Gemma, local, no key (auto-picks the mlx backend on Apple Silicon,
#    downloads ~15GB of weights on first run)
python scripts/run_protocol_gemma.py

# 7. Regenerate the exhibit figures/table -- from the CANONICAL protocol data
#    (LLM_RANDOMNESS_PROTOCOL_DATA_ROOT), not from what steps 5-6 just wrote --
#    these scripts have no flag to point at your own results_* output instead
export LLM_RANDOMNESS_PROTOCOL_DATA_ROOT=/path/to/protocol_results
python scripts/reconstruct_gpt_plot.py
python scripts/reconstruct_original_deepseek_plot.py
python scripts/reconstruct_gemma_plot.py
python scripts/variance_diagnostics.py

# 8. To check your OWN fresh run (steps 5-6) against the canonical data instead
#    of just regenerating the published exhibit -- deepseek and gemma only,
#    no equivalent script exists for GPT
python scripts/crosscheck_deepseek.py
python scripts/crosscheck_gemma.py
```

Step 5 is slow and billed against your API (~3–4.5h / ~1.5–2.5h total, rough estimate — see the table above); step 6 is ~3.5h, free, but is a one-time ~15GB download.

---

## Running Gemma locally

`scripts/run_protocol_gemma.py` needs no key, but has its own prerequisites for perfect reproducibility. This section covers the **macOS/MLX backend** — the one actually used for the paper's Figure 3 (right). A second, **Linux/CUDA backend** also exists (`--backend cuda`, auto-selected off Apple Silicon, verified live on real hardware) — see [Local Gemma Reproducibility](#local-gemma-reproducibility-macos--linuxcuda) below.

- **An Apple Silicon Mac (arm64) with Metal.** MLX is Mac-only. Reference machine for perfect reproducibility: macOS 26, arm64.
- **About 15 GB of free disk** for the model weights, plus enough unified memory to hold a 26B-parameter model at 4-bit.
- **`mlx`, `mlx-vlm>=0.6.4`, `huggingface_hub`** — already in `requirements.txt`, platform-marked so they only install on Apple Silicon. 0.6.4 is the minimum, since the prefix caching relies on prompt-cache support that earlier versions lack. Reference versions: `mlx` 0.31.2, `mlx-vlm` 0.6.4, `huggingface_hub` 1.11.0.
- **`src/llm_randomness/providers/gemma_cache.py`** prefills each prompt once and reuses the KV cache across repeats — roughly 1 minute per firm instead of 52. This file does not ship with the original notebook as distributed (see its own docstring).

The model itself downloads automatically on first run from a **pinned revision** of `unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit`, so every replicator gets byte-identical weights. It is the **MLX 4-bit build, not a GGUF** — if you already have Gemma-4 via LM Studio or Ollama, do not point the script at it; that is a different quantization on a different runtime and will not reproduce these numbers.

**You can of course install Gemma-4 on other devices (PCs), either via huggingface/unsloth or with tools such as LM Studio; but `providers/gemma.py` will need to point to the right install path.**

### Running time (M1 Pro / 32GB)

Measured directly by timing `CachedGemmaSession.generate()` calls individually against the pinned weights, on an Apple M1 Pro with 32GB unified memory, using `gemma_cache.py`:

| Call | Time |
|---|---|
| Session init (one-time prefill) | 41.9s |
| Average of 10 subsequent `generate()` calls | 0.21s |

Clean output throughout (`neutral`/`Neutral`), no leaked template tokens. Extrapolated to the paper's actual settings (100 firms × 2 temperatures × 200 runs = 400 generations/firm, one shared model instance, firms processed sequentially): **42s prefill + 400 × 0.21s ≈ 127s/firm × 100 firms ≈ 3.5 hours total**.


### Local Gemma Reproducibility (macOS / Linux+CUDA)

Gemma is the one exhibit that needs a specific accelerator, which is why it alone has two backends:

| | macOS/MLX | Linux/CUDA |
|---|---|---|
| Script | `scripts/run_protocol_gemma.py` (`--backend mlx`, auto on Apple Silicon) | same script (`--backend cuda`, auto elsewhere) |
| Weights | `unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit`, pre-quantized, pinned revision | `unsloth/gemma-4-26B-A4B-it`, full precision (~50GB download), quantized **on load** via bitsandbytes — pinned revision, but a genuinely different quantization kernel than the MLX build (there is no pre-quantized bnb-4bit repo for this checkpoint) |
| Status | **Measured, verified live** against pinned weights — see timings above | **Verified live** by [@larsvilhuber](https://github.com/larsvilhuber) on 2x RTX 3060 (12GB each) — see [PR #18](../../pull/18)/[#22](../../pull/22) comments. Re-testing in progress on larger single-card hardware (A40/A6000 Ada, 48GB) and dual-P100 (16GB/32GB) nodes |

**What a Linux box needs:**
1. NVIDIA GPU + a driver new enough for your target CUDA version (`nvidia-smi` on the host to check).
2. Enough GPU memory for whichever precision you run — roughly 18GB (4-bit), ~28GB (8-bit), 50GB+ (bf16, unquantized). A single 48GB card (A40, RTX 6000/A6000 Ada) should clear 4-bit and 8-bit alone; a 12GB-class consumer card or a 16GB P100 can't hold even the 4-bit model alone and needs `--device auto` (the default) to split across multiple GPUs. `bf16`, **not** `fp16` — Gemma is known to overflow (NaN/garbage output) in float16; bf16 is what Ampere-and-newer cards actually support.
3. ~50GB+ free disk for the full-precision checkpoint (larger than the MLX build, since quantization happens on load here rather than ahead of time), plus enough system RAM to stream it through during loading — the loader reads the checkpoint with plain file reads rather than mmap, so peak host RAM is ~1GB regardless of checkpoint size (a 50GB mmap was refused outright on a smaller-RAM box).
4. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` set in the environment — without it, 4bit/batch_size=1 ran out of memory on a long prompt even though it fits in principle.

```
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the cu1xx matching your driver
pip install -r requirements.txt -r requirements-cuda.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/run_protocol_gemma.py --backend cuda
```

**Running Gemma as a reported hardware test** (one machine, one run ID, START/END comments, a `results: <run-id>` PR into `results_hardware/`): follow [HARDWARE-GEMMA-REPORTING.md](HARDWARE-GEMMA-REPORTING.md), which also lists the known platform issues.

`manifest.json` is written next to the results on every run (either backend) — git commit, OS/arch, resolved package versions, model repo + revision, device, seed — so any output directory is self-describing (see `src/llm_randomness/manifest.py`).

A third script, `scripts/run_protocol_gemma_cuda.py`, is not about reproducing Figure 3 — it runs Gemma under a small grid of precision/batch-size configs on one firm to check the robustness claim in referee comment #14 (does determinism hold *within* a config, do different configs *disagree*). A config that doesn't fit in GPU memory (e.g. CUDA OOM) is recorded in `manifest.json`'s `failed_configs` instead of crashing the whole run, so a partial grid on a smaller box still produces a usable result. See issues #14 and #17.

---

## Gemma Results on different Hardware

**Reference machine: `PTL11077-M1Pro10c-gemma-2026-11-13`** (Florian's MacBook Pro, Apple M1 Pro, MLX backend). This is the run behind the paper's published Gemma results and figures (`figures/Gemma_4_tstat_distribution_reconstruction.*`). Every other hardware run below is a reproducibility check against it, not a replacement for it.

All machines with a Gemma hardware-reproducibility run so far (`results_hardware/`, campaign tracked in PR #25/#28/#33, HARDWARE-GEMMA-REPORTING.md):

| Run folder | Hardware | Backend |
|---|---|---|
| `PTL11077-M1Pro10c-gemma-2026-11-13` | Apple M1 Pro (10-core), MacBook Pro — **reference/paper** | MLX, 4-bit |
| `PCPEM52119-M4-gemma-2026-11-13` | Apple M4 (base, 10-core), Mac mini | MLX, 4-bit |
| `il-lv39-m1-m4max40c-gemma-2026-11-13T1511` | Apple M4 Max (40-core GPU), Mac Studio | MLX, 4-bit |
| `cbsugpu06-A40-gemma-2026-11-13T1515` | NVIDIA A40, SLURM cluster | CUDA, bitsandbytes 4-bit |
| `cv-ai-RTX3060x2-gemma-2026-11-13T1546` | NVIDIA RTX 3060 x2 | CUDA, bitsandbytes 4-bit |
| `cbsugpu06-A40x2-gemma-2026-11-16T2055` | NVIDIA A40 x2, model split across cards | CUDA, bitsandbytes 4-bit |
| `cbsugpu10-A6000-gemma-2026-11-13T1515` | NVIDIA RTX 6000 Ada (49 GB), SLURM cluster | CUDA, bitsandbytes 4-bit |
| `cv-ai-RTX3060x2-gemma-2026-11-16T1504` | NVIDIA RTX 3060 x2 (re-run) | CUDA, bitsandbytes 4-bit |

### The closest possible comparison: reference vs `PCPEM52119-M4`

Of all pairs in this campaign, the reference machine and `PCPEM52119-M4` are the closest it gets to "identical computing setup" on genuinely different physical hardware: same backend (MLX), same quantized model revision (`unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit @ 6b06e97d84a3`), same `mlx` version (`0.32.4`), same `transformers` version (`5.22.2`), run against the same shared input filings and the same shared returns data. The only thing that differs is the chip (M1 Pro vs M4).

Despite that, at T=0 the two runs disagree on exactly 2 of 100 firms — **NSC** and **VRSN** — each flipping to the opposite label on the other machine, consistently across all 200 repeated runs on each side. A full audit was run to rule out a mundane data error (missing row, mismatched Yahoo pull, different input text) before taking this as a genuine finding:

| Check | Result |
|---|---|
| Input filings (NSC.txt, VRSN.txt, all 100) | identical, single shared file — not duplicated per run |
| Yahoo returns data | identical, single shared file — not duplicated per run |
| Model weights/revision | identical (`6b06e97d84a3`) |
| Firm count, T=0 row count | identical: 100 firms, 20,000 rows each |
| Internal consistency (200 runs/firm at T=0) | perfect — each firm's output is 100% stable across all 200 runs on a given machine |
| Actual divergence | exactly 2 firms, NSC and VRSN — clean, deterministic, 100%-consistent flip in opposite directions on each machine |

No data-pipeline error, no missing rows, no mismatched inputs. With the software stack held essentially fixed, two firms still land on opposite sides of a near-tied next-token logit purely because of the chip they ran on — the cleanest demonstration in this campaign that hardware alone, independent of software version or quantization scheme, can flip a result.

### Headline results across all machines

| Hardware | Backend | T=0 coefficient (SD) | T=1.5 mean coefficient (SD) |
|---|---|---|---|
| **PTL11077 (M1 Pro) — reference** | MLX | −0.1224 (0) | −0.1245 (0.0261) |
| PCPEM52119 (M4) | MLX | −0.1386 (0) | −0.1335 (0.0351) |
| il-lv39 (M4 Max) | MLX | −0.1386 (0) | −0.1361 (0.0315) |
| cbsugpu06 (A40) | CUDA | −0.0718 (0) | −0.104 (0.113) |
| cv-ai (RTX 3060 x2) | CUDA | **no estimate — all 20,000 T=0 outputs are `neutral`, zero variance in tone, regression not identified. Reproduced on re-run (PR #47), byte-identical; not a fluke.** | −0.0505 (0.129) |
| cbsugpu06 (A40 x2, model split) | CUDA | −0.0718 (0) — byte-identical to 1x A40 run; splitting the model across 2 cards is not the cause of the RTX 3060's zero variance | −0.104 (0.113) |
| cbsugpu10 (RTX 6000 Ada, 49GB) | CUDA | −0.0718 (0, t=−0.264) — T=0 identical to A40 | −0.088 (0.100) |
| cv-ai (RTX 3060 x2, re-run) | CUDA | **no estimate — all 20,000 T=0 outputs `neutral` again, byte-identical to two prior runs on this machine. Confirms zero variance is a stable property of this card/driver, not noise.** | −0.051 (0.129) |

### Variance diagnostics and label instability across machines (`hardware_summary_tables.py`)

Same three diagnostics as the R1 referee table (`overleaf/MS_submission/R1-comment8.tex`: SD(coef) across runs relative to mean within-run SE, firms-ever-flip-label, pairwise run agreement), computed per hardware machine instead of per model, plus the full `label_instability.py` breakdown (K, k, agreement) for each. Regenerate with:

```
python scripts/hardware_summary_tables.py
```

**SD(coef) across runs / mean within-run SE** — how big the across-run spread of the tone coefficient is relative to the precision a single run already reports. Interpretation: ratio $\ll 1$ means rerunning adds negligible uncertainty beyond standard sampling noise; ratio $\approx 1$ means LLM-output variation across runs is of the same order as the within-run SE a single run reports, so quoting just that one run's SE understates true uncertainty; ratio $\gg 1$ means the reported within-run SE is not a reliable guide to how much the coefficient actually moves on rerun, and quoting it alone would be misleading:

| Machine | SD(coef)/mean SE, T=0 | SD(coef)/mean SE, T=1.5 |
|---|---|---|
| PTL11077 (M1 Pro) — reference | $<0.001$ | 0.183 |
| PCPEM52119 (M4) | $<0.001$ | 0.247 |
| il-lv39 (M4 Max) | $<0.001$ | 0.222 |
| cbsugpu06 (A40) | $<0.001$ | 0.486 |
| cv-ai (RTX 3060 x2) | — (no tone variance at T=0, see above) | 0.550 |
| cbsugpu06 (A40 x2) | $<0.001$ | 0.486 |
| cbsugpu10 (RTX 6000 Ada) | $<0.001$ | 0.424 |
| cv-ai (RTX 3060 x2, re-run) | — (no tone variance at T=0, see above) | 0.550 |

**Label instability** — K = firms that ever take more than one distinct label across the 200 runs (/100); k = mean per-run disagreement with that firm's own majority-vote label; agreement = mean pairwise run agreement, same metrics as [the label-instability counting exercise](#counting-exercise-label-instability-across-runs-label_instabilitypy) below, run per machine instead of per API model:

| Machine | K (T=0) | k (T=0) | Agreement % (T=0) | K (T=1.5) | k (T=1.5) | Agreement % (T=1.5) |
|---|---|---|---|---|---|---|
| PTL11077 (M1 Pro) — reference | 0 | 0.0 | 100.0 | 25 | 1.69 | 97.8 |
| PCPEM52119 (M4) | 0 | 0.0 | 100.0 | 31 | 0.99 | 98.3 |
| il-lv39 (M4 Max) | 0 | 0.0 | 100.0 | 31 | 0.96 | 98.3 |
| cbsugpu06 (A40) | 0 | 0.0 | 100.0 | 54 | 1.31 | 97.8 |
| cv-ai (RTX 3060 x2) | 0 | 0.0 | 100.0 | 52 | 1.48 | 97.6 |
| cbsugpu06 (A40 x2) | 0 | 0.0 | 100.0 | 54 | 1.31 | 97.8 |
| cbsugpu10 (RTX 6000 Ada) | 0 | 0.0 | 100.0 | 58 | 1.47 | 97.7 |
| cv-ai (RTX 3060 x2, re-run) | 0 | 0.0 | 100.0 | 52 | 1.48 | 97.7 |

At T=0 every machine is internally perfectly stable (K=0, 100% agreement) — the point of this pair of tables is T=1.5: label churn scales with the SD(coef)/SE ratio across machines (CUDA cards both flip more labels and show a bigger coefficient spread than the MLX machines), consistent with the backend-level disagreement already shown in [the closest-comparison section](#the-closest-possible-comparison-reference-vs-pcpem52119-m4) above.

Underlying CSVs: `data/crosscheck/hardware_variance_diagnostics.csv`, `data/crosscheck/hardware_label_instability.csv`.

---

## Cross-checking against the paper's data, and regenerating figures in a new palette

The `run_protocol_*.py` scripts above write to local `results_*/` folders — your own rerun. The **data actually behind the published figures** lives in a separate canonical location, referenced from `scripts/protocol_data.py`:

```python
PROTOCOL_DATA_ROOT = Path(
    "/Users/.../llm_randomness_replication/results"
)  # a shared Google Drive folder
PROTOCOL_DEEPSEEK_DIR = PROTOCOL_DATA_ROOT / "protocol_results_deepseek_v4pro_sentiment"
PROTOCOL_GEMMA_DIR = PROTOCOL_DATA_ROOT / "protocol_results_gemma_sentiment"
PROTOCOL_GPT_DIR = PROTOCOL_DATA_ROOT / "protocol_results_gpt56luna_sentiment"
```

**This path is machine-specific** (it points at a local Google Drive mount) and is not portable to another replicator's machine as shipped — edit `PROTOCOL_DATA_ROOT` to point at wherever you keep the paper's original per-firm CSVs before running any script in this section. All scripts below import from `protocol_data.py` rather than hardcoding the path, so it only needs to change in one place.

### Cross-checking a local rerun (`crosscheck_deepseek.py`, `crosscheck_gemma.py`)

Regresses a local `results_*/` rerun and the canonical protocol data against the **same** cached stock-returns series (`data/crosscheck/returns_2025.csv` — fetched once, reused, so any t-stat difference is attributable to LLM output drift, not to returns pulled on a different day), then reports summary stats and a Kolmogorov–Smirnov test comparing the two t-statistic distributions.

```
python scripts/crosscheck_deepseek.py
python scripts/crosscheck_gemma.py
```

Output: `data/crosscheck/{results,protocol}_{deepseek,gemma}_sentiment_regressions.csv`, `data/crosscheck/{deepseek,gemma}_crosscheck_ks_test.csv`, and (deepseek only) an overlay plot `data/crosscheck/deepseek_crosscheck.pdf`.

Only DeepSeek and Gemma are set up this way — there is no local `results_openai/` rerun to compare the GPT protocol data against. **`crosscheck_gemma.py` needs a caveat every time you read its output**: as of this writing the local `results_gemma/` rerun is far from complete (well under the paper's 100 firms), so its regressions run on a much smaller, noisier cross-section than the 100-firm protocol data — don't read a t-stat/significance gap here as drift until the firm counts actually match.

### Regenerating the model-output figures in a new palette

`overleaf/figures/*.pdf` (the published figures) are never touched by any script in this repo — regeneration always writes to `figures/` instead, so you can compare old and new side by side before deciding to swap anything into the paper or slides.

```
python scripts/reconstruct_original_deepseek_plot.py    # -> Figure 3 (left)
python scripts/reconstruct_gpt_plot.py                  # -> Figure 2
python scripts/reconstruct_gemma_plot.py                # -> Figure 3 (right)
```

Each reads raw per-firm CSVs straight from `protocol_data.py`'s canonical paths (not from any locally cached regression output), regresses against the cached returns series, and plots in the shared style defined in `plot_style.py` (colors, font scale, tick formatting — one definition, so all three stay visually consistent).

**Why these scripts exist as a *reconstruction*, not just a recolor.** The provider modules' own `plot_tstat_distribution` (in `src/llm_randomness/providers/{deepseek,openai_gpt}.py`, lifted near-verbatim from the corresponding notebook cell) draws a single-axis density histogram with a KDE overlay. That is **not** what the published PDFs in `overleaf/figures/` actually look like — those are dual-axis (or single-axis for GPT) plain percentage-of-runs histograms with no KDE curve. Confirmed the underlying t-statistics match exactly between the two rendering styles, so this is a plotting-code mismatch, not a data mismatch — filed as [issue #6](https://github.com/floswald/llm-randomness/issues/6) on this repo. `reconstruct_*.py` matches the *published* chart style (what a reader of the paper actually sees); `replot_new_palette.py` matches the *shipped provider-module* chart style (what running the notebooks/scripts as-is actually produces). Both exist because they answer different questions — regenerate from whichever one you actually want to compare against.

The GPT protocol folder's name is a known historical misnomer: it was named `...gpt56sol...` (suggesting the Sol/flagship tier) but its contents are `gpt-5.6-luna`, the model actually cited in the paper text and behind `gpt_56_luna_tstat_distribution.pdf`. `protocol_data.py` points at the corrected folder name (`...gpt56luna...`) and sets `GPT_MODEL_ID` accordingly.

### Counting exercise: label instability across runs (`label_instability.py`)

A separate question from the t-statistic spread above: **even when aggregate output looks stable, which individual firms get mislabeled keeps changing between runs.** For each model/condition, this script computes, from the raw (non-digitized) `output` strings:

- **K** — how many firms take more than one distinct label across all repeated runs ("ever disagrees with its own majority vote").
- **k** — averaged over all runs, how many firms a single run disagrees with relative to its own majority vote ("typical-run disagreement").
- **Mean pairwise run agreement** — sampled run pairs, fraction of firms labeled identically (what a replicator actually experiences on rerun).

```
python scripts/label_instability.py
```

`K` and `k` answer different questions on the same 100 firms: `k` is small (e.g. DeepSeek at default temperature: 2.8 firms per run, ~97% looks "stable") while `K` is large (69 firms disagree in *at least one* of the 200 runs) — a rotating minority draws from most of the sample, not a fixed unlucky few. There is no ground truth in this corpus, so this measures **label churn relative to the majority vote**, not accuracy — the script's docstring and printed output are explicit about that distinction.

Includes a built-in check: the paper (`overleaf/MS_submission/MS_revision.tex:328`) states that exactly 2 of the 100 firms get different DeepSeek sentiment classifications across repeated requests at `temperature=0.0`. The script asserts this on every run and prints PASS/FAIL — if it fails, treat the rest of its output with caution (bug, or the protocol data has drifted since the paper's numbers were pulled).

Output: `data/crosscheck/label_instability.csv`.

---

## Illustration: what "next token" actually means (`next_token_figure.py`)

Not part of the paper. A teaching diagram for the mechanism everything else in this package measures the variability of: a short sentence is tokenized, run through Gemma in one forward pass, and each token's full output probability vector (262,144 entries, abbreviated) is drawn next to it, with the top-5 continuations of the last position called out.

```
python scripts/next_token_figure.py                              # -> figures/gemma_next_token_predictions.png
python scripts/next_token_figure.py "The capital of France is"   # -> top-5 next tokens on stdout, no figure
```

Same Apple-Silicon/MLX requirements and same pinned weights as `run_protocol_gemma.py`; `--model` (with `--revision none`) swaps in a smaller MLX model for a quicker look.

By default the prompt is **not** run through the chat template — unlike every other Gemma path here — because the point is raw continuation of the literal text. That default is wrong for instruction-shaped prompts: raw, the model has no reason to obey an instruction, it just continues the sentence containing it. Pass `--chat` to ask the instruction-tuned model instead:

```
python scripts/next_token_figure.py "reply with a weekday: the second day of the week is"
  1. ' the'  p = 0.4344    2. ' looking'  p = 0.2325    3. ' typically'  p = 0.0626

python scripts/next_token_figure.py --chat "reply with a weekday: the second day of the week is"
  1. 'Tuesday'  p = 0.9924    2. 'Monday'  p = 0.0076    (rest ~0)
```

Also: BOS is prepended even though the tokenizer omits it, because without it this checkpoint degenerates into echoing the token it was just shown ("The capital of France is" continues " is is is is"). The chat template supplies its own BOS, so `--chat` finds one rather than adding another. Probabilities come from the 4-bit-quantized checkpoint, so the ranking of the top few tokens is meaningful and the third decimal is not.

---

## 10-K corpus reproduction (optional)

`item1_and_item1a_excerpts/` ships pre-built. To rebuild it from scratch (e.g. to verify the extraction logic, or because you want a different firm subset):

```
python scripts/build_10k_corpus.py --subset-n 50
```

This makes **~500 live requests to SEC EDGAR** and writes **~2.3 GB of raw filings** under `data/replication_10k_corpus/data/full_filings/`. Budget disk space and time (up to a few hours). EDGAR is public (no API key), but its policy requires a descriptive `User-Agent` — set yours at the top of `src/llm_randomness/filings/fetch_full_10k.py` (`HEADERS`) before running.

Pipeline: fetch full 10-Ks (`fetch_full_10k.py`) → flag Item 1A presence → extract Item 1A (`extract_item1a.py`) → extract Item 1 + prepend it (`extract_item1_item1a.py`) → token-count with pinned Qwen/Gemma tokenizers → select the `--subset-n` shortest filings by Gemma token count. Only the last three mechanical steps (presence flag, token counting, subset selection) live in `build_10k_corpus.py` itself; the three extraction steps are the validated modules in `src/llm_randomness/filings/`.

**Determinism:** EDGAR serves each firm's *latest* 10-K, so the exact filing set depends on when this runs — running later can pick up newer filings that weren't available when the paper's corpus was built. Token counts, by contrast, are pinned: the Qwen and Gemma tokenizers are pinned by revision, so `qwen_tokens`/`gemma_tokens` are identical for every replicator running against the same excerpts. The Item 1A presence flag (`flag_item1a_presence` in `build_10k_corpus.py`) is a lightweight reconstruction, since its original intermediate file wasn't archived — checked against ground truth, it yields 497 eligible filings, the figure `extract_item1a.py`'s validation was built against.

---

## Limitations

- **Results are reproducible in method, not bit-for-bit.** OpenAlex is updated daily, so Part 1 counts drift over time and the current calendar year is always partial. The API-based Part 2 scripts query commercial models whose weights and defaults change without notice — the *point* of the paper is that repeated identical calls do not return identical answers. The Gemma script is the controlled counterpart: pinned weights on local hardware, where `temperature=0.0` is genuinely deterministic — verified live, including the determinism check across repeated `temperature=0.0` calls (see [Running time](#running-time-m1-pro--32gb) above).
- **Stock returns are downloaded from Yahoo Finance at runtime** (via `yfinance`) rather than shipped, so Part 2's regression step depends on an external service.
- Part 1 matches titles and abstracts only; papers without an indexed abstract can match only on their title, making all shares mild under-estimates.
- `digitize_sentiment` genuinely differs by provider: DeepSeek and Gemma default any unparseable output to neutral (never dropped); OpenAI GPT drops it instead (excluded from the regression via `dropna`). This is preserved intentionally, not a bug — see `src/llm_randomness/providers/*.py` docstrings.
