# Replication package

Code and data for the paper **[Randomness in large language models: what researchers need to know (and report)**](https://arxiv.org/abs/2607.24372).

The package has two independent halves, each with its own CLI script. Nothing is shared between them apart from `requirements.txt`, so either can be run on its own.

| Part | Entry point | Figures in the paper |
|---|---|---|
| **1. LLM mentions in the academic literature** | `scripts/run_papers.py` | 1, A1, A2 |
| **2. Sentiment protocol: output variability** | `scripts/run_protocol_{deepseek,openai_gpt,gemma}.py` | Figure 3 left, Figure 2, Figure 3 right |

Original notebooks are kept in `notebooks/` as historical reference — read-only, not maintained. Scripts under `scripts/` are the maintained entry points; see [Notebooks (historical)](#notebooks-historical) below.

---

## Contents

```
src/llm_randomness/                  installable package -- the logic behind every script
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
    anthropic.py                     Claude Opus, single condition -- added separately,
                                     not part of the paper's figures

scripts/                             CLI entry points -- run these
  run_papers.py                      Part 1
  run_protocol_deepseek.py           Part 2, DeepSeek
  run_protocol_openai_gpt.py         Part 2, OpenAI GPT
  run_protocol_gemma.py              Part 2, Gemma (local)
  run_protocol_anthropic.py          Part 2, Claude Opus (not in the paper)
  build_10k_corpus.py                rebuild the 10-K excerpt corpus from scratch (optional)

notebooks/                           original notebooks -- historical reference, not maintained
data/journals.xlsx                   1,822 journals with AJG 2024 ratings, ISSNs, FT50 flags
data/replication_10k_corpus/         10-K corpus pipeline's data seed + its own README
item1_and_item1a_excerpts/           Item 1 and Item 1A excerpts, one file per firm, 100 firms
tests/                               pytest suite -- see Running tests below
requirements.txt
```

Running the scripts creates `data/llm_mentions_<scope>.xlsx`, `results_deepseek/`, `results_openai/`, `results_gemma/`, `results_anthropic/`, and a `figures/` folder. None of these are distributed here — they are produced by the code.
The value `<scope>` in the first file is user specified. In the baseline analysis in the paper, `SCOPE = "4"`.

## Install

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

The suite is offline and free by default (network/paid-API/MLX-marked tests are deselected automatically — see `tests/conftest.py`). Covers the papers-matching logic, journal-scope cumulativity, 10-K extraction heuristics, and all four providers' sentiment digitization, resumability, mocked-payload request shape, and regression code.

### API keys

**Part 1 needs no key.** OpenAlex is free and open, and its daily API limits are sufficient for one full run (but maybe not more).

**Part 2 requires you to supply your own key, one per provider you run.** None are included in this package. Set it as an environment variable — never paste a key into a script or notebook:

```
export DEEPSEEK_API_KEY=...
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...     # only if you run the 4th provider (not in the paper)
```

- **DeepSeek** — [platform.deepseek.com/api_keys](https://platform.deepseek.com/api_keys)
- **OpenAI** — [platform.openai.com/api-keys](https://platform.openai.com/api-keys)
- **Anthropic** — [console.anthropic.com](https://console.anthropic.com/settings/keys)

You only need the key for the script you intend to run; providers are independent. All bill per token, so **running Part 2 will charge your own account**: 40,000 calls for DeepSeek, 20,000 for OpenAI at the shipped settings (the same 20,000-call default applies to the optional Anthropic run). A key can also be passed directly with `--api-key` instead of the environment variable.

### Running Gemma locally

`scripts/run_protocol_gemma.py` needs no key, but has its own prerequisites for perfect reproducibility:

- **An Apple Silicon Mac (arm64) with Metal.** MLX is Mac-only — this script does not run on Colab, Linux or CUDA. Reference machine for perfect reproducibility: macOS 26, arm64.
- **About 15 GB of free disk** for the model weights, plus enough unified memory to hold a 26B-parameter model at 4-bit.
- **`mlx`, `mlx-vlm>=0.6.4`, `huggingface_hub`** — already in `requirements.txt`, platform-marked so they only install on Apple Silicon. 0.6.4 is the minimum, since the prefix caching relies on prompt-cache support that earlier versions lack. Reference versions: `mlx` 0.31.2, `mlx-vlm` 0.6.4, `huggingface_hub` 1.11.0.
- **`src/llm_randomness/providers/gemma_cache.py`** prefills each prompt once and reuses the KV cache across repeats — roughly 1 minute per firm instead of 52. This file does not ship with the original notebook as distributed (see its own docstring); it has been reconstructed here from the notebook's call sites and grounded in `mlx-vlm`'s real, installed prompt-cache API — but is **not verified against the pinned model weights**, so treat the Gemma path's "perfect reproducibility" claim as unconfirmed until someone runs it end-to-end.

The model itself downloads automatically on first run from a **pinned revision** of `unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit`, so every replicator gets byte-identical weights. It is the **MLX 4-bit build, not a GGUF** — if you already have Gemma-4 via LM Studio or Ollama, do not point the script at it; that is a different quantization on a different runtime and will not reproduce these numbers.

**You can of course install Gemma-4 on other devices (PCs), either via huggingface/unsloth or with tools such as LM Studio; but `providers/gemma.py` will need to point to the right install path.**

### Running time (measured, M1 Pro / 32GB)

The notebook's own claim of "roughly 1 minute per firm instead of 52" (line 103 above) was **not reproduced** on this machine. Measured directly by timing `CachedGemmaSession.generate()` calls individually against the real pinned weights, on an Apple M1 Pro with 32GB unified memory:

| Call | Time |
|---|---|
| First call for a firm (includes the KV-cache prefill) | 35.8s |
| Average of 10 subsequent calls (should be cache-warm, decode-only) | 34.5s |

The first call and the cache-reused calls are statistically indistinguishable — no measurable caching speedup was observed under these conditions. Extrapolated to the paper's actual settings (100 firms × 2 temperatures × 200 runs = 40,000 generations total, one shared model instance, firms processed sequentially) at ~34.5s/generation: **40,000 × 34.5s ≈ 1.38M seconds ≈ 383 hours ≈ 16 days of continuous, unattended running** — not the ~1.7 hours the "1 min/firm" claim would imply.

**A likely confound, not (necessarily) a property of the code:** this machine runs Microsoft Defender for Endpoint under a centrally managed policy (`mdatp health` shows `real_time_protection_enabled: true [managed]` — locked, cannot be disabled locally). Real-time endpoint scanning was consuming ~80% CPU (`wdavdaemon_unprivileged`) throughout this measurement, directly competing with MLX for CPU/memory bandwidth. A folder exclusion for `~/.cache/huggingface` was added (`mdatp exclusion folder add`, not policy-locked), which should reduce file-scan overhead on model loading, but likely does not address the per-generation cost measured above, since Defender's behavioral/endpoint-security-extension monitoring (separate from file scanning) stays active regardless of folder exclusions and generation itself is in-process Metal compute, not file I/O.

**Bottom line:** if you're on a monitored/managed machine, budget for the possibility that a full local Gemma reproduction takes on the order of **days, not hours** — measure a small calibration run yourself (a few `generate()` calls, timed) before committing to an unattended multi-day run, since the true bottleneck (raw MLX/Metal throughput vs. endpoint-security contention) has not been isolated here.

---

## Part 1 — LLM mentions in the academic literature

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

**No API key is required** — OpenAlex's free allowance (100,000 calls/day) is ample. The fetch is resumable: completed journals are recorded in the workbook and skipped on a re-run. Output: `data/llm_mentions_<scope>.xlsx` and three figures under `figures/`.

> **What this measures, and what it does not.** It captures *academic mindshare* — how visible a model is in the scholarly record — not commercial market share. Open-weight models are over-represented because researchers can run and fine-tune them, closed API usage is largely invisible, and common-word model names carry noise.

---

## Part 2 — Sentiment protocol: output variability

Measures how much a model's output varies across repeated, *identical* requests, and what that variation does to a downstream empirical result. Each model scores the sentiment of an annual-report excerpt for 100 firms, the call is repeated many times, one cross-sectional regression of 2025 stock returns on sentiment is run per repeat, and the distribution of the resulting t-statistics is plotted.

Four scripts cover four access modes:

| Script | Model | Conditions | Needs |
|---|---|---|---|
| `run_protocol_deepseek.py` | DeepSeek (API) | two — `temperature` omitted vs `0.0` | `DEEPSEEK_API_KEY`, paid |
| `run_protocol_openai_gpt.py` | OpenAI GPT (API) | one — no `temperature` parameter exposed | `OPENAI_API_KEY`, paid |
| `run_protocol_gemma.py` | Gemma, **run locally** | two — `temperature` `0.0` vs `1.5` | A working Gemma-4 installation |
| `run_protocol_anthropic.py` | Claude Opus (API) — *not in the paper* | one — no temperature axis | `ANTHROPIC_API_KEY`, paid |

```
export DEEPSEEK_API_KEY=...
python scripts/run_protocol_deepseek.py
```

Each script reads the filings shipped in `item1_and_item1a_excerpts/`. For full reproducibility, `scripts/build_10k_corpus.py` (see below) rebuilds that corpus from scratch via SEC EDGAR.

**The three API scripts make paid calls.** At the shipped settings that is 40,000 calls (DeepSeek) and 20,000 calls (OpenAI GPT, Claude Opus), billed to your own account at your provider's per-token rate. Use `--n-runs` to shrink this for a smoke test — e.g. `--n-runs 1` — before committing to a full paid run.

All four scripts are resumable: each firm is written as it completes, so an interrupted run picks up where it stopped, and `--skip-regression` stops after generation + combine if you just want the raw outputs.

### The Claude Opus run (`run_protocol_anthropic.py`)

Added on request, alongside the paper's original three providers — its results are not part of the paper and reproduce no published figure. It mirrors `run_protocol_openai_gpt.py`'s design exactly (single condition, no temperature axis) so its output is directly comparable to that run if you want to extend the analysis yourself.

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

- **Results are reproducible in method, not bit-for-bit.** OpenAlex is updated daily, so Part 1 counts drift over time and the current calendar year is always partial. The API-based Part 2 scripts query commercial models whose weights and defaults change without notice — the *point* of the paper is that repeated identical calls do not return identical answers. The Gemma script is the controlled counterpart: pinned weights on local hardware, where `temperature=0.0` is genuinely deterministic — though see the `gemma_cache.py` reconstruction note above.
- **Stock returns are downloaded from Yahoo Finance at runtime** (via `yfinance`) rather than shipped, so Part 2's regression step depends on an external service.
- Part 1 matches titles and abstracts only; papers without an indexed abstract can match only on their title, making all shares mild under-estimates.
- `digitize_sentiment` genuinely differs by provider: DeepSeek and Gemma default any unparseable output to neutral (never dropped); OpenAI GPT and Claude Opus drop it instead (excluded from the regression via `dropna`). This is preserved intentionally, not a bug — see `src/llm_randomness/providers/*.py` docstrings.

## Data provenance

`data/journals.xlsx` combines the **Chartered ABS Academic Journal Guide 2024** (titles and ratings) with ISSNs resolved through OpenAlex and Financial Times 50 flags. The AJG is the copyright of the Chartered Association of Business Schools; consult its terms before redistributing the ratings.

`item1_and_item1a_excerpts/` contains excerpts of Item 1 (Business) and Item 1A (Risk Factors) from the 2025 annual filings of **S&P 500 firms**, one plain-text file per firm, named by ticker symbol. To limit cost, the sample selects the firms with the **shortest excerpts by character count** — 100 firms here. The retrieval and extraction pipeline is `scripts/build_10k_corpus.py` (SEC EDGAR fetch, structured-metadata filing selection, then the Item 1A / Item 1 boundary-detection logic in `src/llm_randomness/filings/`) — see [10-K corpus reproduction](#10-k-corpus-reproduction-optional) above for the full pipeline and its determinism caveat. The exact filing set and retrieval date for the shipped 100-firm sample specifically were not separately archived; re-running the pipeline reproduces the method, not necessarily byte-identical filings, per that same caveat.

Bibliographic data are from OpenAlex, released under CC0.

## Notebooks (historical)

`notebooks/` holds the original Jupyter notebooks this package was built from, unmodified. They are kept for provenance and are not the maintained entry point — `scripts/` is. Known issues in the notebooks as shipped, fixed in the `scripts/`/`src/` version and documented in git history:

- `run_protocol_deepseek.ipynb` references an undefined `TOTAL_PER_FIRM` and would `NameError` on first run.
- `run_protocol_gemma.ipynb` imports a `gemma_cache.py` that does not exist anywhere in this repository.
- All three sentiment-protocol notebooks' combine/regression steps are affected by `Path.glob("*.csv")` also matching `"*.tmp.csv"`, pulling in-progress partial-firm rows into the "final" output (and, for Gemma, double-counting them).

Run `pytest tests/` for the full picture of what's pinned and why.
