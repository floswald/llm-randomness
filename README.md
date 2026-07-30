# Replication package

Code and data for the paper **[Randomness in large language models: what researchers need to know (and report)**](https://arxiv.org/abs/2607.24372).

The package has two independent halves, each with its own notebooks. Nothing is shared between them apart from `requirements.txt`, so either can be run on its own.

| Part | Notebooks | Figures in the paper |
|---|---|---|
| **1. LLM mentions in the academic literature** | `fetch_papers_local.ipynb` | 1, A1, A2 |
| **2. Sentiment protocol: output variability** | `run_protocol_deepseek.ipynb`, `run_protocol_openai_gpt.ipynb`, `run_protocol_gemma.ipynb` | Figure 3 left, Figure 2, Figure 3 right |

---

## Contents

```
scripts/llm_market_share.py          model catalogue (212 models, 40 providers), umbrella
                                     terms, open/closed-weight classification, study window
scripts/fetch_papers.py              harvesting engine: journal resolution, local matching,
                                     false-positive QA, resumable workbook persistence
data/journals.xlsx                   1,822 journals with AJG 2024 ratings, ISSNs, FT50 flags
item1_and_item1a_excerpts/           Item 1 and Item 1A excerpts, one file per firm, 100 firms
fetch_papers_local.ipynb             Part 1, run locally (Jupyter, VS Code, Positron)
run_protocol_deepseek.ipynb          Part 2, DeepSeek (two temperature conditions) => for Figure 3 (left)
run_protocol_openai_gpt.ipynb        Part 2, OpenAI GPT (single condition) => for Figure 2
run_protocol_gemma.ipynb             Part 2, Gemma run locally (two temperatures) => for Figure 3 (right)
requirements.txt
```

Running the notebooks creates `data/llm_mentions_<scope>.xlsx`, `results_deepseek/`, `results_openai/`, `results_gemma/` and a `figures/` folder. None of these are distributed here — they are produced by the code.
The value <scope> in the first file is user specified. In the baseline analysis in the paper, SCOPE = "4".

## Install

Python 3.9+ and:

```
pip install -r requirements.txt
```

### API keys

**Part 1 needs no key.** OpenAlex is free and open, and its daily API limits are sufficient for one full run (but maybe not more).

**Part 2 requires you to supply your own key, one per provider.** None are included in this package. Create an account, generate a key, and paste it into the `API_KEY` field at the top of the authentication cell (Section 0) of the notebook you want to run:

- **DeepSeek** — [platform.deepseek.com/api_keys](https://platform.deepseek.com/api_keys)
- **OpenAI** — [platform.openai.com/api-keys](https://platform.openai.com/api-keys)

You only need the key for the notebook you intend to run; the two are independent. Both providers bill per token, so **running Part 2 will charge your own account**: 40,000 calls for DeepSeek, 20,000 for OpenAI at the shipped settings.

> **Clear the `API_KEY` field before sharing or committing a notebook**, so your key does not travel with the file.

### Running Gemma locally

`run_protocol_gemma.ipynb` needs no key, but has its own prerequisites for perfect reproducibility:

- **An Apple Silicon Mac (arm64) with Metal.** MLX is Mac-only — this notebook does not run on Colab, Linux or CUDA. Reference machine for perfect reproducibility: macOS 26, arm64.
- **About 15 GB of free disk** for the model weights, plus enough unified memory to hold a 26B-parameter model at 4-bit.
- **`pip install "mlx-vlm>=0.6.4" huggingface_hub`** — 0.6.4 is the minimum, since the prefix caching relies on prompt-cache support that earlier versions lack. Reference versions: `mlx` 0.31.2, `mlx-vlm` 0.6.4, `huggingface_hub` 1.11.0.
- **`gemma_cache.py` beside the notebook.** It prefills each prompt once and reuses the KV cache across repeats — roughly 1 minute per firm instead of 52.

The model itself downloads automatically on first run from a **pinned revision** of `unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit`, so every replicator gets byte-identical weights. It is the **MLX 4-bit build, not a GGUF** — if you already have Gemma-4 via LM Studio or Ollama, do not point the notebook at it; that is a different quantization on a different runtime and will not reproduce these numbers. The notebook's own setup section has the full detail.

**You can of course install Gemma-4 on other devices (PCs), either via huggingface/unsloth or with tools such as LM Studio; but the notebook will need to point to the right install path**


---

## Part 1 — LLM mentions in the academic literature

Measures how often individual large language models, and the generic vocabulary around them ("LLM", "generative AI", …), are **named in published research**, by journal and by year, using the [OpenAlex](https://openalex.org) catalogue.

Open either notebook, set `SCOPE` in the config cell, and run all cells sequentially. Journal coverage is set by the Academic Journal Guide rating: `"ft50"`, or `"4*"`, `"4"`, `"3"`, `"2"`, `"1"` (cumulative, so `"4"` means 4\* and 4).

| `SCOPE` | journals | API calls | runtime |
|---|---|---|---|
| `ft50` | 50 | ~280 | ~1 min |
| `4*` | 47 | ~250 | ~1 min |
| `4` | 145 | ~800 | ~5 min |
| `3` | 468 | ~2,650 | ~15 min |
| `1` | 1,822 | ~10,000 | ~45 min |

**No API key is required** — OpenAlex's free allowance (100,000 calls/day) is ample. The fetch is resumable: completed journals are recorded in the workbook and skipped on a re-run.

> **What this measures, and what it does not.** It captures *academic mindshare* — how visible a model is in the scholarly record — not commercial market share. Open-weight models are over-represented because researchers can run and fine-tune them, closed API usage is largely invisible, and common-word model names carry noise.

---

## Part 2 — Sentiment protocol: output variability

Measures how much a model's output varies across repeated, *identical* requests, and what that variation does to a downstream empirical result. Each model scores the sentiment of an annual-report excerpt for 100 firms, the call is repeated many times, one cross-sectional regression of 2025 stock returns on sentiment is run per repeat, and the distribution of the resulting t-statistics is plotted.

Three notebooks cover three access modes:

| Notebook | Model | Conditions | Needs |
|---|---|---|---|
| `run_protocol_deepseek.ipynb` | DeepSeek (API) | two — `temperature` omitted vs `0.0` | API key, paid |
| `run_protocol_openai_gpt.ipynb` | OpenAI GPT (API) | one — no `temperature` parameter exposed | API key, paid |
| `run_protocol_gemma.ipynb` | Gemma, **run locally** | two — `temperature` `0.0` vs `1.5` | A working Gemma-4 installation |

The notebooks fetch the filings that were downloaded in the /item1_and_item1a_excerpts/ folder. For full reproducibility, we also provide the code that fetches the filings in the /data/replication_10k_corpus/ folder. 

**The two API notebooks make paid calls.** At the shipped settings that is 40,000 calls (DeepSeek) and 20,000 calls (OpenAI), billed to your own account at your provider's per-token rate. Each needs its provider's key — see [API keys](#api-keys) above.

All three notebooks are resumable: each firm is written as it completes, so an interrupted run picks up where it stopped.

---

## Limitations

- **Results are reproducible in method, not bit-for-bit.** OpenAlex is updated daily, so Part 1 counts drift over time and the current calendar year is always partial. The two API notebooks query commercial models whose weights and defaults change without notice — the *point* of the paper is that repeated identical calls do not return identical answers. The Gemma notebook is the controlled counterpart: pinned weights on local hardware, where `temperature=0.0` is genuinely deterministic.
- **Stock returns are downloaded from Yahoo Finance at runtime** (via `yfinance`) rather than shipped, so Part 2's regression step depends on an external service.
- Part 1 matches titles and abstracts only; papers without an indexed abstract can match only on their title, making all shares mild under-estimates.

## Data provenance

`data/journals.xlsx` combines the **Chartered ABS Academic Journal Guide 2024** (titles and ratings) with ISSNs resolved through OpenAlex and Financial Times 50 flags. The AJG is the copyright of the Chartered Association of Business Schools; consult its terms before redistributing the ratings.

`item1_and_item1a_excerpts/` contains excerpts of Item 1 (Business) and Item 1A (Risk Factors) from the 2025 annual filings of **S&P 500 firms**, one plain-text file per firm, named by ticker symbol. To limit cost, the sample selects the firms with the **shortest excerpts by character count** — 100 firms here. *[TODO: state how the filings were retrieved (source and date) and how Item 1 / Item 1A were extracted.]*

Bibliographic data are from OpenAlex, released under CC0.
