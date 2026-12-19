# Randomness in LLMs Replication Package

This repository contains code and data for the paper [**Randomness in large language models: what researchers need to know (and report)**](https://arxiv.org/abs/2607.24372) by Guillaume Coqueret, Joan Llull, Florian Oswald, Christophe Pérignon, Christoph Scheuch and Lars Vilhuber.

The paper shows that LLM outputs can vary across repeated, identical requests and proposes what researchers should report about it. The package reproduces its two empirical parts. Part 1 counts how often economics and business journals mention LLMs, using OpenAlex records of the 145 journals rated 4* or 4 in the Academic Journal Guide. Part 2 asks DeepSeek, OpenAI GPT and a locally run Gemma 4 to classify the sentiment of 10-K excerpts of 100 S&P 500 firms, repeats each request 200 times, and regresses 2025 stock returns on the labels of each run to show how much the t-statistic moves. Gemma runs on eight machines show how hardware alone changes the labels. The package ships all inputs and model outputs, so `make` rebuilds every exhibit offline in under a minute. The same `Makefile` can also rerun the models, with the API runs billed to your own account, and re-download all inputs.

## Data Availability Statement

All data used in this project are publicly available. The repository ships all data in `data/` except the model weights, which `make download` fetches from Hugging Face; a Zenodo deposit of the weights (below) is the fallback if an upstream repository is renamed, gated or removed. We provide details below for each data set.

### Zenodo Deposits

This replication package is archived on Zenodo across three linked deposits:

| Deposit | DOI | Contents |
|---|---|---|
| Replication package | [10.5281/zenodo.24198290](https://doi.org/10.5281/zenodo.24198290) | This README, `CITATION.cff`, and the code and data zips (everything in this repository except the model weights) |
| Supplementary data: MLX models | [10.5281/zenodo.24555340](https://doi.org/10.5281/zenodo.24555340) | Gemma 4 MLX, Gemma 2 and Qwen 3 weights, for the default Apple Silicon/MLX backend |
| Supplementary data: CUDA model weights | [10.5281/zenodo.24556928](https://doi.org/10.5281/zenodo.24556928) | The full-precision Gemma 4 snapshot, for the optional Linux/NVIDIA CUDA backend |

The model weight deposits are optional: `make download` gets the same weights straight
from Hugging Face, and the code works without ever touching Zenodo. The two weight
deposits exist so the exact bytes used in the paper stay citable and retrievable even if
the Hugging Face repositories disappear.

### Statement about Rights

- We certify that the authors of the manuscript have legitimate access to and permission to use the data used in this manuscript.
- We certify that the authors of the manuscript have documented permission to redistribute/publish the data contained within this replication package.

### Data License

Our own data, figures and tables are distributed under a Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0) license, the license of the S&P 500 constituents from Wikipedia. Third-party data and model weights keep their original licenses, listed for each source below and in `LICENSE.txt`: the journal list (proprietary, redistributed with permission), OpenAlex metadata (CC0), the SEC filings (public records), the Yahoo Finance prices (Yahoo terms of service), Gemma 4 and Qwen 3 (Apache 2.0) and Gemma 2 (Gemma Terms of Use).

### Details for Each Data Source

#### Academic Journal Guide

The Chartered Association of Business Schools maintains a list of academic journals in business and management, the Academic Journal Guide (AJG). The 2024 edition covers 1,822 journals across 22 fields and grades each on a scale of 1, 2, 3, 4 and 4*, with 4* for journals of distinction. We use the AJG to select the journals for our analysis of LLM mentions in published articles.

- Data source: Chartered Association of Business Schools
- URL: https://charteredabs.org/academic-journal-guide/academic-journal-guide-2024
- Access: free, registration required
- License: proprietary
- Download method: manual (last retrieved on 2026-11-13)
- Original data included: yes, in `data/journals.xlsx` (only the subset of 145 journals rated 4* or 4)

#### OpenAlex

OpenAlex is an open index of more than 300 million scholarly works, run by the nonprofit OurResearch. We use OpenAlex to fetch the titles and abstracts of the articles of AJG journals of `data/journals.xlsx` published from 1 January 2020 to 31 October 2026.

We ship every matched article with its OpenAlex ID, title, the matched term and whether the match was in the title or the abstract. We do not ship the abstracts of the papers for copyright reasons. The end date is fixed in `src/llm_randomness/papers/fetch.py` (`END`), so a later run asks for the same publication window instead of a window that grows with the run date. OpenAlex might still add and correct records for past dates, so a later run might differ from the shipped data.

- Data source: OpenAlex API
- URL: https://help.openalex.org/api/
- Access: free; an API key (free registration) is required to page beyond 200 results per query
- License: CC0, except abstracts
- Download method: automatic (last retrieved on 2026-11-23)
- Original data included: yes, in `data/llm_mentions.xlsx`

#### S&P 500 Constituents

The S&P 500 index comprises roughly 500 large US companies listed on US exchanges. We take the list of constituents from the Wikipedia article "List of S&P 500 companies", which reports each firm's ticker, name, GICS sector and sub-industry, headquarters, date added to the index, SEC Central Index Key (CIK) and founding year. The list defines the firm universe for the SEC filings below. The CIK links each firm to its filings on EDGAR.

- Data source: Wikipedia
- URL: https://en.wikipedia.org/wiki/List_of_S%26P_500_companies
- Access: public
- License: CC BY-SA 4.0
- Download method: manual (last retrieved on 2026-11-13)
- Original data included: yes, as `data/sp500_constituents.csv`

#### SEC Annual Filings

US public companies file an annual report on Form 10-K with the Securities and Exchange Commission (SEC), which publishes it on its EDGAR system. Item 1 (Business) describes the firm's operations, while Item 1A (Risk Factors) lists the risks management considers material. We use the combined Item 1 and Item 1A text of the 100 S&P 500 firms as the input documents for the sentiment protocol. We select the 100 firms with the shortest excerpts by token count.

The package includes the full 10-Ks of the 100 firms as retrieved (`raw_html/`), their extracted text (`text/`), the manifest recording which filing was selected for each firm and its SHA-256 hashes (`full_10k_filings_manifest.csv`), and the Item 1 and Item 1A excerpts that Part 2 reads (`item1_and_item1a_excerpts/`). `scripts/build_10k_corpus.py --skip-fetch` rebuilds the excerpts from the filings (see `prepare` in [Description of Programs](#description-of-programs)). Snap-on (SNA) and Textron (TXT) end fiscal 2025 on 3 January 2026, so the pipeline counts a fiscal year ending in the first week of January towards the previous year.

- Data source: U.S. Securities and Exchange Commission, EDGAR
- URL: https://www.sec.gov/edgar/search/ (filings); https://data.sec.gov/submissions/ (filing metadata)
- Access: public, no registration
- License: public domain
- Download method: automatic (last retrieved on 2026-11-13)
- Original data included: yes, `data/sec_filings/` holds the filings of the 100 firms of our sample

#### Yahoo Finance

Yahoo Finance provides daily stock prices. We compute each firm's calendar-2025 return (1 January 2025 to 31 December 2025) from dividend- and split-adjusted closing prices and regress it on the LLM's sentiment scores.

The package includes only the small sample of daily prices for the 100 firms in our sample.

- Data source: Yahoo Finance, accessed through the Python package `yfinance`
- URL: https://finance.yahoo.com/
- Access: public, no registration
- License: Yahoo terms of service; personal, non-commercial use
- Download method: automatic (last retrieved on 2026-11-13)
- Original data included: yes, `data/yahoo_prices_raw.csv` holds the daily prices and `data/yahoo_returns_annual.csv` the calendar-2025 return per firm

#### Gemma LLM Weights

Gemma is an open-weight LLM family released by Google. We use two generations, both run locally and both downloaded from Hugging Face in conversions by third parties. The revisions are pinned in `src/llm_randomness/models.py`. Pinning the revision guarantees byte-identical weights for every download from Hugging Face. It does not protect against a third-party repository being renamed, gated or removed, which is why we include the models in the replication package.

**Gemma 4.** The main model of the paper is the 26B mixture-of-experts instruction-tuned Gemma 4, in conversions published by Unsloth. The 4-bit MLX conversion runs on Apple Silicon and produces all Gemma results in the paper. The full-precision weights serve only the optional NVIDIA/CUDA backend.

- Data source: Unsloth, via Hugging Face
  - `unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit`, revision `6b06e97d84a334c3ec934d61d4f5c80fb2b889d6` (16 GB)
  - `unsloth/gemma-4-26B-A4B-it`, revision `60941ad6341d0b7af91277ff25c4175f08b56819` (52 GB, optional)
- URL: https://huggingface.co/unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit and https://huggingface.co/unsloth/gemma-4-26B-A4B-it
- Access: public, no registration or cost
- License: Apache 2.0 ([Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license))
- Download method: automatic (last retrieved on 2026-11-13)
- Original data included: not in this repository; archived in the [Zenodo MLX models](https://doi.org/10.5281/zenodo.24555340) and [Zenodo CUDA weights](https://doi.org/10.5281/zenodo.24556928) deposits (see Zenodo Deposits above)

**Gemma 2.** The small 2B instruction-tuned Gemma 2, in the 4-bit MLX conversion published by the MLX Community, illustrates next-token probabilities next to Gemma 4 and generates sampled sentence continuations.

- Data source: MLX Community, via Hugging Face (`mlx-community/gemma-2-2b-it-4bit`, revision `2c715097ff9c081a6ac1e5cd239e2ac756b5bd99`, 1.5 GB)
- URL: https://huggingface.co/mlx-community/gemma-2-2b-it-4bit
- Access: public, no registration or cost
- License: [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy)
- Download method: automatic (last retrieved on 2026-11-13)
- Original data included: not in this repository; archived in the [Zenodo MLX models](https://doi.org/10.5281/zenodo.24555340) deposit (see Zenodo Deposits above)

#### Qwen LLM Weights

Qwen is an open-weight LLM family released by Alibaba. We use only the tokenizer of the smallest Qwen 3 model, to count tokens in the 10-K corpus. The revision is pinned in `src/llm_randomness/models.py`. Pinning the revision guarantees byte-identical weights for every download from Hugging Face. It does not protect against a third-party repository being renamed, gated or removed, which is why we include the model in the replication package.

- Data source: MLX Community, via Hugging Face (`mlx-community/Qwen3-0.6B-4bit`, revision `73e3e38d981303bc594367cd910ea6eb48349da8`, 0.35 GB)
- URL: https://huggingface.co/mlx-community/Qwen3-0.6B-4bit
- Access: public, no registration or cost
- License: Apache 2.0
- Download method: automatic (last retrieved on 2026-11-13)
- Original data included: not in this repository; archived in the [Zenodo MLX models](https://doi.org/10.5281/zenodo.24555340) deposit (see Zenodo Deposits above)

## Computational Requirements

### Software Requirements

All code is in Python. The paper's results were produced with Python 3.13.5 on macOS 15.7.7 (Apple Silicon).

The core packages are `pandas` (3.1.1), `statsmodels` (0.15.0), `matplotlib` (3.11.2), `openai` (3.50.0), `transformers` (5.22.2) and, on Apple Silicon, `mlx` (0.32.4) and `mlx-vlm` (0.7.12). The Python version is pinned in `.python-version`, and all dependencies and their exact versions are recorded in `pyproject.toml` and `uv.lock`. On the reference Mac, `uv.lock` reproduces the exact package versions behind the paper's results. The packages can be installed via `uv sync`.

The optional `cuda` extra adds the NVIDIA backend for Gemma: `torch` (2.11.0, CUDA 12.8), `accelerate` (1.15.0) and `bitsandbytes` (0.50.2), the versions of the paper's CUDA runs, plus `torchvision`. The packages can be installed via `uv sync --extra cuda`.

Executing different parts of the pipeline requires `make`. A simple stand-in bash script without the need for `make` to execute the steps to reproduce the paper exhibits only is provided in `scripts/make_exhibits.sh`. Full package functionality requires `make`.

### Controlled Randomness

The package separates randomness we control from randomness we measure.

- **API models (DeepSeek, OpenAI GPT).** We set no seed: the APIs offer no way to make outputs reproducible, and the variation across repeated calls is what we measure. A new run reproduces the distribution of results, not the individual outputs.
- **Gemma, MLX backend.** `mx.random.seed(0)` is set once before the first generation, in `src/llm_randomness/providers/gemma.py:190`. Outputs at temperature 0 are deterministic on a given machine. With the seed fixed, outputs at temperature 1.5 also repeat on the same machine and software. Different hardware gives different outputs even with the same seed.
- **Gemma, CUDA backend.** `torch.manual_seed(seed)` with `seed = 0` by default, in `src/llm_randomness/providers/gemma_cuda.py:429`.
- **Gemma 2.** The seed is set for each continuation in `src/llm_randomness/providers/gemma_variants.py` (`DEFAULT_SEED = 1`).

### Memory, Runtime, Storage Requirements

The `Makefile` offers three paths of increasing depth (see [Instructions for Replicators](#instructions-for-replicators)). Their requirements differ:

| Path | Command | Hardware | Runtime | Storage | Cost |
|---|---|---|---|---|---|
| (i) Exhibits from the deposited data | `make exhibits` | any machine, 2 CPU cores, 8 GB RAM | < 1 min | ~400 MB | none |
| (ii) Regenerate the labels, then (i) | `make labels exhibits` | Gemma: Apple Silicon with ≥ 32 GB unified memory, or NVIDIA GPUs with ≥ 18 GB memory in total; DeepSeek and OpenAI GPT: any machine | Gemma 2 h 39 min on the M1 Pro; DeepSeek ~3–4.5 h; OpenAI GPT ~1.5–2.5 h | + ~19 GB model weights in `data/models/` (+52 GB for the CUDA backend) | 40,000 DeepSeek (3.7 USD) and 20,000 OpenAI API calls (49 USD) |
| (iii) Re-download all inputs, then (ii) | `make all` | as (ii), plus network access | (ii) plus up to a few hours for EDGAR | + ~2.3 GB of 10-K filings | as (ii) |

The code was last run on 13 November 2026 on a MacBook Pro with an Apple M1 Pro chip (10 cores), 32 GB unified memory and macOS 15.7.7. Between 13 and 16 November 2026 the Gemma protocol also ran on Apple M4 and M4 Max machines and on NVIDIA RTX 3060, A40 and RTX 6000 Ada GPUs. [HARDWARE-GEMMA-REPORTING.md](HARDWARE-GEMMA-REPORTING.md) documents these runs.

## Description of Programs

The `Makefile` is the single entry point. It runs every step in the correct order. The steps:

| Target | What it does | Scripts |
|---|---|---|
| `download` | models from Hugging Face, articles from OpenAlex, 10-Ks from EDGAR, prices from Yahoo Finance | `download_models.py`, `run_papers.py --fetch-only`, `build_10k_corpus.py --fetch-only`, `download_returns.py` |
| `prepare` | Item 1 and Item 1A excerpts from the 10-Ks; abstracts removed from the OpenAlex workbook | `build_10k_corpus.py --skip-fetch`, `strip_abstracts.py` |
| `labels-local` | Gemma on the local machine; next-token probabilities of Gemma 2 and Gemma 4; sampled Gemma 2 sentence continuations | `run_protocol_gemma.py`, `crosscheck_gemma.py`, `promote_labels.py`, `next_token_topk.py`, `sentence_variants.py` |
| `labels-remote` | DeepSeek and OpenAI GPT through their APIs (`labels-deepseek`, `labels-gpt`) | `run_protocol_deepseek.py`, `run_protocol_openai_gpt.py`, `crosscheck_deepseek.py`, `promote_labels.py` |
| `figures` | all figures into `figures/` | `run_papers.py --skip-fetch`, `reconstruct_*.py`, `plot_next_token_topk.py`, `plot_sentence_variants.py` |
| `tables` | diagnostics into `data/crosscheck/`, all tables as LaTeX into `tables/` | `variance_diagnostics.py`, `label_instability.py`, `build_*_table.py`, `hardware_summary_tables.py`, `hardware_audit_table.py` |
| `test` | the offline test suite | `pytest` |

`labels` runs `labels-local` and `labels-remote`. `exhibits` runs `figures` and `tables`. `all` runs `download prepare labels exhibits`.

The repository is organized as follows:

- `scripts/`: one command-line script per step.
- `src/llm_randomness/`: the library behind the scripts: `papers/` (journal matching), `filings/` (10-K extraction), `providers/` (one module per model), `models.py` (pinned model revisions) and `manifest.py` (provenance written next to every model run).
- `data/`: all inputs and the deposited model outputs. `data/protocol_results/` holds the labels behind the figures, `data/crosscheck/` the diagnostics behind the tables.
- `figures/`: figure outputs.
- `tables/`: LaTeX tables.
- `tests/`: `pytest` suite. Network, paid-API and MLX tests are deselected by default (see `tests/conftest.py`).

### Code License

The code is licensed under the Modified BSD License (BSD-3-Clause). See `LICENSE.txt` for details.

## Instructions for Replicators

1. Download entire replication package (or at least `llm-randomness-code.zip` and `llm-randomness-data.zip`) from [zenodo deposit 10.5281/zenodo.24198290](https://doi.org/10.5281/zenodo.24198290).
2. extract both archives, and move `data/` from `llm-randomness-data.zip` into the root of `llm-randomness` so as to reassemble the full package. This is the required structure of the package:
      ```
      .
      ├── CITATION.cff
      ├── data
      ├── figures
      ├── HARDWARE-GEMMA-REPORTING.md
      ├── LICENSE.txt
      ├── Makefile
      ├── pyproject.toml
      ├── README.md
      ├── scripts
      ├── src
      ├── tables
      ├── tests
      └── uv.lock
      ```
3. Make sure `make` is available, otherwise install it for your OS.
4. Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/).
5. Install Python 3.13.5 (pinned in `.python-version`) and all dependencies at their locked versions into `.venv` by running:
   ```bash
   uv sync
   ```
   `mlx` and `mlx-vlm` install only on Apple Silicon. For Gemma on NVIDIA GPUs, see [Gemma on NVIDIA GPUs](#gemma-on-nvidia-gpus).
6. Copy the template for the environment variables `.env.example` into your own `.env` and fill in the keys your path needs. The scripts load `.env` from the project root.
   ```bash
   cp .env.example .env
   ```
   | Variable | Needed for | Where to get it |
   |---|---|---|
   | `OPENALEX_API_KEY` | path (iii), `download-openalex` | [openalex.org/settings/api](https://openalex.org/settings/api), free |
   | `DEEPSEEK_API_KEY` | path (ii), `labels-deepseek` | [platform.deepseek.com/api_keys](https://platform.deepseek.com/api_keys), billed |
   | `OPENAI_API_KEY` | path (ii), `labels-gpt` | [platform.openai.com/api-keys](https://platform.openai.com/api-keys), billed |
   | `SEC_USER_AGENT` | path (iii), `download-sec` | your name and email, e.g. `Jane Doe jane.doe@example.edu`, as [EDGAR's fair-access policy](https://www.sec.gov/os/accessing-edgar-data) requires |
   | `HF_TOKEN` | optional, faster model downloads | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), free |

7. Navigate to the root of the replication package, and run one of the three paths:
   ```bash
   make exhibits
   # alternative route:
   # ./scripts/make_exhibits.sh
   ```
   ```bash
   make labels exhibits
   ```
   ```bash
   make all
   ```
   The `Makefile` runs every step with the Python of `.venv`. Run single providers with `make labels-local`, `make labels-deepseek` or `make labels-gpt`.

**Every step overwrites the deposited files in `data/`.** The exhibits always read `data/`, so a regenerated input flows into every exhibit.

**Model runs replace the labels only when complete.** The runners write to `results_deepseek/`, `results_openai/` and `results_gemma/` first, so an interrupted run resumes where it stopped. Once every firm is done, `crosscheck_*.py` compares the new run with the deposit (results in `data/crosscheck/`) and `promote_labels.py` copies the labels into `data/protocol_results/`. A Gemma run lands in its own folder, `data/protocol_results/gemma_hardware/<host>-gemma-<date>/`, and `REFERENCE_RUN` in that folder names the run the exhibits read.

**Downloads start afresh.** `make download-openalex` and `make download-sec` remove the deposited state on their first call and leave a marker (`data/.download-*`), so a call after an interruption resumes instead of starting over.

### Gemma on NVIDIA GPUs

The paper's Gemma results come from the MLX backend on Apple Silicon. `run_protocol_gemma.py` also has a CUDA backend, selected automatically off Apple Silicon. It loads the full-precision weights and quantizes them to 4 bit on load with `bitsandbytes`, a different quantization from the MLX build, so its labels differ (see the appendix of the paper). It needs an NVIDIA GPU, or several with `--device auto`, with about 18 GB memory in total and about 52 GB of disk for the weights. Use `bf16`, not `fp16`, since Gemma overflows in float16.

```bash
uv sync --extra cuda
```

```bash
uv run python scripts/download_models.py --with-cuda
```

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True make labels-local
```

`uv` installs `torch` and `torchvision` from PyTorch's CUDA 12.8 index. CUDA itself ships inside the wheels, so the host needs only a recent NVIDIA driver. Do not point the scripts at Gemma 4 from LM Studio or Ollama: those are different quantizations and will not reproduce the results. To report a run on new hardware, follow [HARDWARE-GEMMA-REPORTING.md](HARDWARE-GEMMA-REPORTING.md).

### Adding a New Model

To run the sentiment protocol with another LLM, follow [EXTENDING-NEW-MODEL.md](EXTENDING-NEW-MODEL.md).

## List of Tables and Figures

The package reproduces all figures and tables with computed results in the paper. The paper compiles in two variants from the same source: the Management Science version holds Figures 1 to 3 and Tables 1 and 2, while the arXiv version adds an appendix with Tables A1 to A4 and Figures A1 to A4.

| Exhibit | Program | Output file | Notes |
|---|---|---|---|
| Figure 1 | `scripts/run_papers.py --skip-fetch` | `figures/umbrella_adoption.pdf` | from `data/llm_mentions.xlsx` |
| Table 1 | — | — | conceptual, no data |
| Figure 2 | `scripts/reconstruct_gpt_plot.py` | `figures/gpt_56_luna_tstat_distribution_reconstruction.pdf` | |
| Figure 3, left | `scripts/reconstruct_original_deepseek_plot.py` | `figures/deepseek_v4_pro_tstat_distribution_dualaxis_reconstruction.pdf` | |
| Figure 3, right | `scripts/reconstruct_gemma_plot.py` | `figures/Gemma_4_tstat_distribution_reconstruction.pdf` | reads the run named in `REFERENCE_RUN` |
| Table 2 | — | — | conceptual, no data |
| Table A1 | `scripts/hardware_summary_tables.py` | `tables/hardware_results.tex` | from each run's `gemma_sentiment_regressions.csv` |
| Table A2 | `scripts/hardware_audit_table.py` | `tables/hardware_audit.tex` | audit of the M1 Pro and M4 runs; stops if a check fails |
| Table A3 | `scripts/hardware_summary_tables.py` | `tables/hardware_variance_diagnostics.tex` | |
| Table A4 | `scripts/hardware_summary_tables.py` | `tables/hardware_label_instability.tex` | |
| Figure A1 | `scripts/run_papers.py --skip-fetch` | `figures/open_vs_closed.pdf` | |
| Figure A2 | `scripts/run_papers.py --skip-fetch` | `figures/provider_share.pdf` | |
| Figure A3 | — | — | conceptual, no data |
| Figure A4 | `scripts/plot_next_token_topk.py` | `figures/next_token_topk_gemma2.pdf`, `figures/next_token_topk_gemma4.pdf` | from `data/next_token_topk.csv`, written by `scripts/next_token_topk.py` |

## References

Chartered Association of Business Schools. 2024. *Academic Journal Guide 2024*. <https://charteredabs.org/academic-journal-guide/academic-journal-guide-2024>. Accessed 2026-11-13.

OurResearch. 2026. *OpenAlex*. <https://openalex.org>. Accessed 2026-11-23.

U.S. Securities and Exchange Commission. 2026. *EDGAR Full-Text Filings, Form 10-K*. <https://www.sec.gov/edgar/search/>. Accessed 2026-11-13.

Wikipedia. 2026. *List of S&P 500 companies*. <https://en.wikipedia.org/wiki/List_of_S%26P_500_companies>. Accessed 2026-11-13.

Yahoo Finance. 2026. *Historical stock prices*. <https://finance.yahoo.com/>. Accessed 2026-11-13.

Google DeepMind. 2026. *Gemma 4 26B-A4B-it*, Unsloth MLX 4-bit conversion. <https://huggingface.co/unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit>, revision `6b06e97`.

Google DeepMind. 2024. *Gemma 2 2B-it*, MLX Community 4-bit conversion. <https://huggingface.co/mlx-community/gemma-2-2b-it-4bit>, revision `2c71509`.

Qwen Team. 2025. *Qwen3-0.6B*, MLX Community 4-bit conversion. <https://huggingface.co/mlx-community/Qwen3-0.6B-4bit>, revision `73e3e38`.

## Acknowledgements

This README follows the Social Science Data Editors' template, available at <https://social-science-data-editors.github.io/template_README/>.
