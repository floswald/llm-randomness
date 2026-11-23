# Replication of "Randomness in large language models: what researchers need to know
# (and report)". Three paths:
#
#   (i)   make exhibits                        figures and tables from the deposits in data/
#   (ii)  make labels exhibits                 regenerate the labels, then the exhibits
#   (iii) make download prepare labels exhibits   re-download everything first
#
# Every step writes into data/ and overwrites the deposited files there. Model runs 
# write to results_*/ first, so an interrupted run resumes, and replace the labels 
# in data/ only once they are complete.

# Every step runs in the project's virtual environment (see README, Instructions)
PYTHON := .venv/bin/python
ifeq ($(wildcard $(PYTHON)),)
$(error $(PYTHON) not found. Create the environment first: python3 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt)
endif

# Fixed timestamp in the PDF metadata, so re-running a figure leaves the file unchanged
export SOURCE_DATE_EPOCH := 0

# Folder name of a new Gemma run in data/protocol_results/gemma_hardware/
GEMMA_RUN ?= $(shell hostname -s)-gemma-$(shell date +%Y-%m-%d)

# A bare `make` builds the exhibits from the deposits, offline
.DEFAULT_GOAL := exhibits

.PHONY: all download download-models download-openalex download-sec download-yahoo \
        prepare labels labels-local labels-remote labels-deepseek labels-gpt \
        exhibits figures tables slides-figures test

all: download prepare labels exhibits

## --- 1. download: raw inputs from the original sources ----------------------------

download: download-models download-openalex download-sec download-yahoo

download-models:
	$(PYTHON) scripts/download_models.py

download-openalex: # needs OPENALEX_API_KEY
	@test -f data/.download-openalex || { rm -f data/llm_mentions.xlsx; touch data/.download-openalex; }
	$(PYTHON) scripts/run_papers.py --fetch-only
	@rm -f data/.download-openalex

download-sec:
	@test -f data/.download-sec || { rm -f data/sec_filings/full_10k_filings_manifest.csv; touch data/.download-sec; }
	$(PYTHON) scripts/build_10k_corpus.py --fetch-only
	@rm -f data/.download-sec

download-yahoo:
	$(PYTHON) scripts/download_returns.py

## --- 2. prepare: raw inputs -> analysis inputs (offline) -----------------------------

prepare:
	$(PYTHON) scripts/build_10k_corpus.py --skip-fetch
	$(PYTHON) scripts/strip_abstracts.py

## --- 3. labels: run the models, then replace the labels in data/ ----------------------

labels: labels-local labels-remote

labels-local:
	$(PYTHON) scripts/run_protocol_gemma.py --results-dir results_gemma \
	    --output-dir data/protocol_results/gemma_hardware/$(GEMMA_RUN)
	$(PYTHON) scripts/crosscheck_gemma.py
	$(PYTHON) scripts/promote_labels.py gemma $(GEMMA_RUN)

labels-remote: labels-deepseek labels-gpt

labels-deepseek: # needs DEEPSEEK_API_KEY
	$(PYTHON) scripts/run_protocol_deepseek.py --results-dir results_deepseek
	$(PYTHON) scripts/crosscheck_deepseek.py
	$(PYTHON) scripts/promote_labels.py deepseek

labels-gpt: # needs OPENAI_API_KEY
	$(PYTHON) scripts/run_protocol_openai_gpt.py --results-dir results_openai
	$(PYTHON) scripts/promote_labels.py gpt

## --- 4. exhibits: figures and tables from data/ (offline) -----------------------------
#
# Overleaf sees only overleaf/, so `figures` and `tables` also copy what the paper and the
# response letter use into overleaf/MS_submission/figures/ and overleaf/MS_submission/tables/.

# Figures of the paper; `figures` copies them into overleaf/MS_submission/figures/
PAPER_FIGURES := umbrella_adoption.pdf open_vs_closed.pdf provider_share.pdf \
                 gpt_56_luna_tstat_distribution_reconstruction.pdf \
                 deepseek_v4_pro_tstat_distribution_dualaxis_reconstruction.pdf \
                 Gemma_4_tstat_distribution_reconstruction.pdf

exhibits: figures tables

figures:
	$(PYTHON) scripts/run_papers.py --skip-fetch
	$(PYTHON) scripts/reconstruct_gpt_plot.py
	$(PYTHON) scripts/reconstruct_original_deepseek_plot.py
	$(PYTHON) scripts/reconstruct_gemma_plot.py
	mkdir -p overleaf/MS_submission/figures
	cp $(PAPER_FIGURES:%=figures/%) overleaf/MS_submission/figures/

tables:
	$(PYTHON) scripts/variance_diagnostics.py
	$(PYTHON) scripts/label_instability.py
	$(PYTHON) scripts/build_variance_diagnostics_table.py
	$(PYTHON) scripts/hardware_summary_tables.py
	$(PYTHON) scripts/build_two_runs_table.py
	mkdir -p overleaf/MS_submission/tables
	cp tables/hardware_*.tex tables/variance_diagnostics.tex overleaf/MS_submission/tables/

slides-figures:
	$(PYTHON) scripts/it_topk_figure.py
	$(PYTHON) scripts/sentence_variants.py

test:
	$(PYTHON) -m pytest
