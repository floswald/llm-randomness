# Replication package

Code and data for the paper **[Randomness in large language models: what researchers need to know (and report)**](https://arxiv.org/abs/2607.24372).

The package has two independent halves, each with its own CLI script. Nothing is shared between them apart from `requirements.txt`, so either can be run on its own.

| Part | Entry point | Figures in the paper |
|---|---|---|
| **1. LLM mentions in the academic literature** | `scripts/run_papers.py` | 1, A1, A2 |
| **2. Sentiment protocol: output variability** | `scripts/run_protocol_{deepseek,openai_gpt,gemma}.py` | Figure 3 left, Figure 2, Figure 3 right |

Original notebooks are kept in `notebooks/` as historical reference — read-only, not maintained. Scripts under `scripts/` are the maintained entry points; see [Notebooks (historical)](#notebooks-historical) below.

---

## Reproducing the paper's exhibits

Every exhibit can be reproduced two ways: **fast**, from the canonical protocol data already collected for the paper (seconds, no API cost, no local GPU), or **from scratch**, by re-running the model calls yourself (hours, paid for the API models, needs a GPU for Gemma). Most readers want the fast path; "from scratch" is there so the paper's claim — repeated identical calls don't return identical answers — can be checked directly rather than taken on faith.

### Fast: regenerate the exhibit files from the canonical data

Requires `LLM_RANDOMNESS_PROTOCOL_DATA_ROOT` set to wherever the three `protocol_results_*` folders live (see `scripts/protocol_data.py`) and the cached returns file `data/crosscheck/returns_2025.csv` (ships in the repo). The `reconstruct_*.py` scripts drop any firm missing from that cache via inner join (no live fetch); `variance_diagnostics.py` fetches any missing firm from Yahoo Finance and extends the cache. Pure CPU, no GPU, no API key, same command on macOS and Linux.

| Exhibit | Script | Output | Runtime (measured, this machine) |
|---|---|---|---|
| Figure 2 (OpenAI GPT) | `scripts/reconstruct_gpt_plot.py` | `figures_new_palette/gpt_56_luna_tstat_distribution_reconstruction.pdf` | ~26s |
| Figure 3, left (DeepSeek) | `scripts/reconstruct_original_deepseek_plot.py` | `figures_new_palette/deepseek_v4_pro_tstat_distribution_dualaxis_reconstruction.pdf` | ~7s |
| Figure 3, right (Gemma) | `scripts/reconstruct_gemma_plot.py` | `figures_new_palette/Gemma_4_tstat_distribution_reconstruction.pdf` | ~5s |
| Variance diagnostics table (referee #11/#13) | `scripts/variance_diagnostics.py` | `data/crosscheck/variance_diagnostics.csv`, `data/crosscheck/deepseek_temp0_distinct_values.csv` | ~20s |

```
export LLM_RANDOMNESS_PROTOCOL_DATA_ROOT=/path/to/protocol_results
python scripts/reconstruct_gpt_plot.py
python scripts/reconstruct_original_deepseek_plot.py
python scripts/reconstruct_gemma_plot.py
python scripts/variance_diagnostics.py
```

### From scratch: regenerate the raw model outputs, then the exhibit

These make real, billed API calls (DeepSeek, OpenAI) or run a 26B-parameter model locally (Gemma) — see [API keys](#api-keys) and [Running Gemma locally](#running-gemma-locally)/[Reproducibility](#reproducibility-macos--linuxcuda) below. Runtimes marked "measured" are from an actual timed run (see the relevant section); the API scripts' runtimes are **not yet measured end-to-end** — rough arithmetic from call count ÷ `MAX_WORKERS` concurrency at a typical ~1–2s/call API latency, flagged as such rather than presented as fact.

| Exhibit | Script | Platform | Runtime (rough, unless noted) |
|---|---|---|---|
| Figure 2 (OpenAI GPT) | `scripts/run_protocol_openai_gpt.py` | any (API) | ~1.5–2.5h for the full 20,000-call run (`--n-runs 1` for a ~1min smoke test) |
| Figure 3, left (DeepSeek) | `scripts/run_protocol_deepseek.py` | any (API) | ~3–4.5h for the full 40,000-call run (`--n-runs 1` for a smoke test) |
| Figure 3, right (Gemma) | `scripts/run_protocol_gemma.py` | macOS/Apple Silicon (`--backend mlx`, default there) or Linux/CUDA, bare-metal venv (`--backend cuda`) | **macOS, measured**: ~3.5h (see [Running time](#running-time-measured-m1-pro--32gb)). **Linux/CUDA**: verified live on real hardware — see [Reproducibility](#reproducibility-macos--linuxcuda) |

The `reconstruct_*.py` scripts and `variance_diagnostics.py` only ever read the canonical protocol data (`LLM_RANDOMNESS_PROTOCOL_DATA_ROOT`) — they have no flag to point at your own fresh `results_*` output instead. To compare your own rerun against the canonical data use `crosscheck_deepseek.py` / `crosscheck_gemma.py` (see [Cross-checking against the paper's data](#cross-checking-against-the-papers-data-and-regenerating-figures-in-a-new-palette) below); there is no equivalent crosscheck script for GPT.

### Quickstart (macOS, full run)

Start to finish, on a Mac, env setup through every exhibit:

```
# 1. clone + enter repo (skip if already there)
git clone git@github.com:floswald/llm-randomness.git
cd llm-randomness

# 2. Python env
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # mlx/mlx-vlm/huggingface_hub install automatically (Apple Silicon marker)

# 3. sanity check -- offline, free, no GPU/API needed
pytest tests/

# 4. Part 1 -- LLM mentions (free, OpenAlex, no key)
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

Step 5 is slow and billed (~3–4.5h / ~1.5–2.5h total, rough estimate — see the table above); step 6 is ~3.5h, measured, free, but is a one-time ~15GB download.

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
    gemma_nexttoken.py               illustrative, not part of the paper: one forward pass,
                                     per-position next-token probability vectors
    anthropic.py                     Claude Opus, single condition -- added separately,
                                     not part of the paper's figures

scripts/                             CLI entry points -- run these
  run_papers.py                      Part 1
  run_protocol_deepseek.py           Part 2, DeepSeek
  run_protocol_openai_gpt.py         Part 2, OpenAI GPT
  run_protocol_gemma.py              Part 2, Gemma (local)
  run_protocol_anthropic.py          Part 2, Claude Opus (not in the paper)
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

Running the scripts creates `data/llm_mentions_<scope>.xlsx`, `results_deepseek/`, `results_openai/`, `results_gemma/`, `results_anthropic/`, and a `figures/` folder. None of these are distributed here — they are produced by the code.
The value `<scope>` in the first file is user specified. In the baseline analysis in the paper, `SCOPE = "4"`.

The cross-checking/regeneration scripts described in [Cross-checking against the paper's data](#cross-checking-against-the-papers-data-and-regenerating-figures-in-a-new-palette) additionally create `data/crosscheck/` and `figures_new_palette/` — also not distributed here.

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

`scripts/run_protocol_gemma.py` needs no key, but has its own prerequisites for perfect reproducibility. This section covers the **macOS/MLX backend** — the one actually used for the paper's Figure 3 (right). A second, **Linux/CUDA backend** also exists (`--backend cuda`, auto-selected off Apple Silicon, verified live on real hardware) — see [Reproducibility (macOS / Linux-CUDA)](#reproducibility-macos--linuxcuda) below.

- **An Apple Silicon Mac (arm64) with Metal.** MLX is Mac-only. Reference machine for perfect reproducibility: macOS 26, arm64.
- **About 15 GB of free disk** for the model weights, plus enough unified memory to hold a 26B-parameter model at 4-bit.
- **`mlx`, `mlx-vlm>=0.6.4`, `huggingface_hub`** — already in `requirements.txt`, platform-marked so they only install on Apple Silicon. 0.6.4 is the minimum, since the prefix caching relies on prompt-cache support that earlier versions lack. Reference versions: `mlx` 0.31.2, `mlx-vlm` 0.6.4, `huggingface_hub` 1.11.0.
- **`src/llm_randomness/providers/gemma_cache.py`** prefills each prompt once and reuses the KV cache across repeats — roughly 1 minute per firm instead of 52. This file does not ship with the original notebook as distributed (see its own docstring); it was missing from this repo entirely until it was supplied directly and verified live against the real pinned weights (~42s one-time prefill per firm, then ~0.2s per repeat generation — see [Running time](#running-time-measured-m1-pro--32gb) below).

The model itself downloads automatically on first run from a **pinned revision** of `unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit`, so every replicator gets byte-identical weights. It is the **MLX 4-bit build, not a GGUF** — if you already have Gemma-4 via LM Studio or Ollama, do not point the script at it; that is a different quantization on a different runtime and will not reproduce these numbers.

**You can of course install Gemma-4 on other devices (PCs), either via huggingface/unsloth or with tools such as LM Studio; but `providers/gemma.py` will need to point to the right install path.**

### Running time (measured, M1 Pro / 32GB)

Measured directly by timing `CachedGemmaSession.generate()` calls individually against the real pinned weights, on an Apple M1 Pro with 32GB unified memory, using the real `gemma_cache.py`:

| Call | Time |
|---|---|
| Session init (one-time prefill) | 41.9s |
| Average of 10 subsequent `generate()` calls | 0.21s |

Clean output throughout (`neutral`/`Neutral`), no leaked template tokens. Extrapolated to the paper's actual settings (100 firms × 2 temperatures × 200 runs = 400 generations/firm, one shared model instance, firms processed sequentially): **42s prefill + 400 × 0.21s ≈ 127s/firm × 100 firms ≈ 3.5 hours total** — in the same ballpark as the notebook's own "~1 minute per firm" claim (this run's constant per-generation overhead is a bit higher, plausibly machine- or Metal-contention-dependent, but the order of magnitude matches).

An earlier, generic reconstruction of `gemma_cache.py` (built from call-site inference before the real file was available) showed **no measurable caching speedup at all** — every call, first or repeat, took ~34s, which would have extrapolated to ~16 days for a full run. The real file's snapshot-and-reconstruct design (see its own docstring) is why: Gemma-4's cache mixes full-attention and sliding-window layers in a way the generic `mlx_vlm` prefix-cache path doesn't handle, so the reconstruction was silently paying full prefill cost on every call.

### Reproducibility (macOS / Linux+CUDA)

Everything else in this package (`run_papers.py`, the DeepSeek/OpenAI/Anthropic API scripts, all `reconstruct_*.py`/`variance_diagnostics.py` analysis scripts) is plain CPU-bound Python — already portable, runs the same command on macOS and Linux. Gemma is the one exhibit that needs a specific accelerator, which is why it alone has two backends:

| | macOS/MLX | Linux/CUDA |
|---|---|---|
| Script | `scripts/run_protocol_gemma.py` (`--backend mlx`, auto on Apple Silicon) | same script (`--backend cuda`, auto elsewhere) |
| Weights | `unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit`, pre-quantized, pinned revision | `unsloth/gemma-4-26B-A4B-it`, full precision (~50GB download), quantized **on load** via bitsandbytes — pinned revision, but a genuinely different quantization kernel than the MLX build (there is no pre-quantized bnb-4bit repo for this checkpoint) |
| Status | **Measured, verified live** against pinned weights — see timings above | **Verified live** by [@larsvilhuber](https://github.com/larsvilhuber) on 2x RTX 3060 (12GB each) — see [PR #18](../../pull/18)/[#22](../../pull/22) comments. Re-testing in progress on larger single-card hardware (A40/A6000 Ada, 48GB). Pre-Ampere GPUs (e.g. dual P100) are **not supported**, see below |

**No Docker needed.** A bare-metal venv works — CUDA/cuDNN/cuBLAS come bundled in PyTorch's own `cu12x` Linux wheels as `nvidia-*` pip packages, and bitsandbytes ships prebuilt CUDA binaries; you don't install a separate CUDA toolkit, only the host NVIDIA driver. (An earlier version of this section specified a `Dockerfile.cuda` built on `nvcr.io/nvidia/pytorch` — removed after live testing showed it added two extra host requirements, Docker Engine and the NVIDIA Container Toolkit, for no real benefit: the NGC image's own bundled torch build can't be installed outside that image, making a plain `pip install torch==X.Y.Z` from the public index *easier* to reproduce exactly, not harder.)

**What a Linux box needs:**
1. NVIDIA GPU with **compute capability 8.0 or higher (Ampere or newer**, e.g. RTX 30xx/40xx, A40, A6000/RTX 6000 Ada, A100/H100), plus a driver new enough for your target CUDA version (`nvidia-smi` on the host to check). **Pre-Ampere cards (Pascal P100, Volta V100, Turing T4/RTX 20xx) are not supported.** They have no native bf16, so PyTorch's SDPA has no flash or memory-efficient bf16 kernel there. It falls back to the "math" backend, which materialises the full L×L attention matrix, and prefill on the long 10-K excerpts runs out of memory (verified on 2x P100 16GB: every firm OOMed, failed allocations up to ~46 GiB; see PR #25, run `cbsugpu03-P100x2-gemma-2026-11-11`). fp16 would get the efficient kernel but overflows for Gemma (next point), so there is no supported workaround.
2. Enough GPU memory for whichever precision you run — roughly 18GB (4-bit), ~28GB (8-bit), 50GB+ (bf16, unquantized). A single 48GB card (A40, RTX 6000/A6000 Ada) should clear 4-bit and 8-bit alone; a 12GB-class consumer card can't hold even the 4-bit model alone and needs `--device auto` (the default) to split across multiple GPUs. `bf16`, **not** `fp16` — Gemma is known to overflow (NaN/garbage output) in float16; bf16 is what Ampere-and-newer cards actually support.
3. ~50GB+ free disk for the full-precision checkpoint (larger than the MLX build, since quantization happens on load here rather than ahead of time), plus enough system RAM to stream it through during loading — the loader reads the checkpoint with plain file reads rather than mmap, so peak host RAM is ~1GB regardless of checkpoint size (a 50GB mmap was refused outright on a smaller-RAM box).
4. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` set in the environment — without it, 4bit/batch_size=1 ran out of memory on a long prompt even though it fits in principle.

```
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the cu1xx matching your driver
pip install -r requirements.txt -r requirements-cuda.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/run_protocol_gemma.py --backend cuda
```

`manifest.json` is written next to the results on every run (either backend) — git commit, OS/arch, resolved package versions, model repo + revision, device, seed — so any output directory is self-describing (see `src/llm_randomness/manifest.py`).

A third script, `scripts/run_protocol_gemma_cuda.py`, is not about reproducing Figure 3 — it runs Gemma under a small grid of precision/batch-size configs on one firm to check the robustness claim in referee comment #14 (does determinism hold *within* a config, do different configs *disagree*). A config that doesn't fit in GPU memory (e.g. CUDA OOM) is recorded in `manifest.json`'s `failed_configs` instead of crashing the whole run, so a partial grid on a smaller box still produces a usable result. See issues #14 and #17.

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

### Model headline numbers

Parameter counts and vocabulary size for the two Gemma checkpoints were **confirmed against the local MLX weights** (`~/.cache/huggingface/hub`, summed tensor shapes / `config.json`); everything else is taken from the vendor's own technical report, or marked undisclosed where none exists. "Training compute" for the two rows that have a published token count is **not** a vendor figure — it's the standard `6 × active-params × tokens` back-of-envelope estimate, shown only as an order-of-magnitude sanity check.

| Model | Role here | Parameters | Vocab size | Training tokens | Training compute (FLOPs) |
|---|---|---|---|---|---|
| Gemma-2-2B-it (4-bit, MLX) | illustrative figures (`next_token_figure.py`-style demos, slides) | **2.6B** — confirmed from local weights | **256,000** — confirmed from local `config.json` | ~2T (Gemma 2 technical report) | ~3×10²² (estimated) |
| Gemma-4-26B-A4B-it (4-bit, MLX) | Part 2 protocol, local, Figure 3 (right) | **25.2B total / 3.8B active** — confirmed from local weights + Google's model card | **262,144** — confirmed from local `config.json` | not disclosed | not estimable (tokens undisclosed) |
| DeepSeek-V4-Pro (API) | Part 2 protocol, Figure 3 (left) | 1.6T total / 49B active (DeepSeek technical report) | ~128K (129,280 incl. special tokens) | ~33T | ~1×10²⁵ (estimated) |
| GPT-5.6-luna (API) | Part 2 protocol, Figure 2 | not disclosed | not disclosed | not disclosed | not disclosed |
| Claude Opus 5 (API) | Part 2 protocol, not in the paper | not disclosed | not disclosed | not disclosed | not disclosed |

Notes:
- "Confirmed from local weights" means: the pinned revision in this repo's code (`gemma.py`, `gemma_nexttoken.py`) was downloaded, and parameter/vocab figures were cross-checked against its actual `config.json` and `.safetensors.index.json` — not just quoted from a release blog post.
- DeepSeek, OpenAI, and Anthropic do not ship local weights for these models, so their numbers come entirely from published technical reports (DeepSeek) or are simply unpublished (OpenAI, Anthropic) — treat any parameter-count figure you see for GPT-5.6 or Claude Opus 5 elsewhere online as unverified speculation, not vendor-confirmed.
- The compute estimate uses *active* params for the MoE models (Gemma-4, DeepSeek-V4), since that's what's actually multiplied against each training token; total-param figures (25.2B, 1.6T) describe storage/capacity, not training FLOPs.

---

## Cross-checking against the paper's data, and regenerating figures in a new palette

The `run_protocol_*.py` scripts above write to local `results_*/` folders — your own rerun. The **data actually behind the published figures** lives in a separate canonical location, referenced from `scripts/protocol_data.py`:

```python
PROTOCOL_DATA_ROOT = Path("/Users/.../llm_randomness_replication/results")   # a shared Google Drive folder
PROTOCOL_DEEPSEEK_DIR = PROTOCOL_DATA_ROOT / "protocol_results_deepseek_v4pro_sentiment"
PROTOCOL_GEMMA_DIR    = PROTOCOL_DATA_ROOT / "protocol_results_gemma_sentiment"
PROTOCOL_GPT_DIR      = PROTOCOL_DATA_ROOT / "protocol_results_gpt56luna_sentiment"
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

`MS_submission/figures/*.pdf` (the published figures) are never touched by any script in this repo — regeneration always writes to `figures_new_palette/` instead, so you can compare old and new side by side before deciding to swap anything into the paper or slides.

```
python scripts/reconstruct_original_deepseek_plot.py    # -> Figure 3 (left)
python scripts/reconstruct_gpt_plot.py                  # -> Figure 2
python scripts/reconstruct_gemma_plot.py                # -> Figure 3 (right)
```

Each reads raw per-firm CSVs straight from `protocol_data.py`'s canonical paths (not from any locally cached regression output), regresses against the cached returns series, and plots in the shared style defined in `plot_style.py` (colors, font scale, tick formatting — one definition, so all three stay visually consistent).

**Why these scripts exist as a *reconstruction*, not just a recolor.** The provider modules' own `plot_tstat_distribution` (in `src/llm_randomness/providers/{deepseek,openai_gpt}.py`, lifted near-verbatim from the corresponding notebook cell) draws a single-axis density histogram with a KDE overlay. That is **not** what the published PDFs in `MS_submission/figures/` actually look like — those are dual-axis (or single-axis for GPT) plain percentage-of-runs histograms with no KDE curve. Confirmed the underlying t-statistics match exactly between the two rendering styles, so this is a plotting-code mismatch, not a data mismatch — filed as [issue #6](https://github.com/floswald/llm-randomness/issues/6) on this repo. `reconstruct_*.py` matches the *published* chart style (what a reader of the paper actually sees); `replot_new_palette.py` matches the *shipped provider-module* chart style (what running the notebooks/scripts as-is actually produces). Both exist because they answer different questions — regenerate from whichever one you actually want to compare against.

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

Includes a built-in check: the paper (`MS_submission.tex:357`) states that exactly 2 of the 100 firms get different DeepSeek sentiment classifications across repeated requests at `temperature=0.0`. The script asserts this on every run and prints PASS/FAIL — if it fails, treat the rest of its output with caution (bug, or the protocol data has drifted since the paper's numbers were pulled).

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

- **Results are reproducible in method, not bit-for-bit.** OpenAlex is updated daily, so Part 1 counts drift over time and the current calendar year is always partial. The API-based Part 2 scripts query commercial models whose weights and defaults change without notice — the *point* of the paper is that repeated identical calls do not return identical answers. The Gemma script is the controlled counterpart: pinned weights on local hardware, where `temperature=0.0` is genuinely deterministic — verified live, including the determinism check across repeated `temperature=0.0` calls (see [Running time](#running-time-measured-m1-pro--32gb) above).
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
- `run_protocol_gemma.ipynb` imports a `gemma_cache.py` that was not present anywhere in this repository's git history until it was supplied directly and placed at `src/llm_randomness/providers/gemma_cache.py`.
- All three sentiment-protocol notebooks' combine/regression steps are affected by `Path.glob("*.csv")` also matching `"*.tmp.csv"`, pulling in-progress partial-firm rows into the "final" output (and, for Gemma, double-counting them).

Run `pytest tests/` for the full picture of what's pinned and why.
