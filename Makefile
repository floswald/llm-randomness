# Replication of "Randomness in large language models: what researchers need to know
# (and report)". Run `make` for an overview. Three paths:
#
#   (i)   make exhibits                        figures and tables from the deposits in data/
#   (ii)  make labels exhibits                 regenerate the labels, then the exhibits
#   (iii) make download prepare labels exhibits   re-download everything first
#
# Every step writes into data/ and overwrites the deposited files there; git (or the
# archived package) keeps the originals. Model runs write to results_*/ first, so an
# interrupted run resumes, and replace the labels in data/ only once they are complete.

PY ?= python

# Fixed timestamp in the PDF metadata, so re-running a figure leaves the file unchanged
export SOURCE_DATE_EPOCH := 0

# Folder name of a new Gemma run in data/protocol_results/gemma_hardware/
GEMMA_RUN ?= $(shell hostname -s)-gemma-$(shell date +%Y-%m-%d)

.DEFAULT_GOAL := help

.PHONY: help all download download-models download-openalex download-sec download-yahoo \
        prepare labels labels-local labels-remote labels-deepseek labels-gpt \
        exhibits figures tables slides-figures test

help:
	@echo "Paths"
	@echo "  make exhibits                            (i)   figures and tables from the deposits, offline, < 10 min"
	@echo "  make labels exhibits                     (ii)  regenerate the labels first (Gemma ~3 h; APIs billed)"
	@echo "  make download prepare labels exhibits    (iii) re-download all inputs first"
	@echo ""
	@echo "Steps"
	@echo "  download         models (Hugging Face), OpenAlex, SEC filings (EDGAR), Yahoo Finance"
	@echo "  prepare          10-K excerpts from the filings; abstracts removed from the OpenAlex workbook"
	@echo "  labels-local     Gemma on this machine (Apple Silicon or NVIDIA GPU)"
	@echo "  labels-remote    DeepSeek and OpenAI GPT (needs DEEPSEEK_API_KEY, OPENAI_API_KEY)"
	@echo "  figures          paper and slide figures -> figures/"
	@echo "  tables           tables -> data/crosscheck/, data/prompteng/, overleaf/MS_submission/R1-comment8.tex"
	@echo "  slides-figures   Gemma-2 slide illustrations (Apple Silicon only)"
	@echo "  test             test suite"
	@echo ""
	@echo "Variables: PY=$(PY)  GEMMA_RUN=$(GEMMA_RUN)"

all: download prepare labels exhibits

## --- 1. download: raw inputs from the original sources ----------------------------

download: download-models download-openalex download-sec download-yahoo

download-models:
	$(PY) scripts/download_models.py

# The OpenAlex and EDGAR fetches resume from their existing output, which would make
# them skip everything the deposit already holds. A first call therefore removes that
# state and leaves a marker; a call after an interruption finds the marker and resumes.

download-openalex:          # needs OPENALEX_API_KEY
	@test -f data/.download-openalex || { rm -f data/llm_mentions.xlsx; touch data/.download-openalex; }
	$(PY) scripts/run_papers.py --fetch-only
	@rm -f data/.download-openalex

download-sec:
	@test -f data/.download-sec || { rm -f data/sec_filings/full_10k_filings_manifest.csv; touch data/.download-sec; }
	$(PY) scripts/build_10k_corpus.py --fetch-only
	@rm -f data/.download-sec

download-yahoo:
	$(PY) scripts/download_returns.py

## --- 2. prepare: raw inputs -> analysis inputs (offline) -----------------------------

prepare:
	$(PY) scripts/build_10k_corpus.py --skip-fetch
	$(PY) scripts/strip_abstracts.py

## --- 3. labels: run the models, then replace the labels in data/ ----------------------

labels: labels-local labels-remote

labels-local:
	$(PY) scripts/run_protocol_gemma.py --results-dir results_gemma \
	    --output-dir data/protocol_results/gemma_hardware/$(GEMMA_RUN)
	$(PY) scripts/crosscheck_gemma.py
	$(PY) scripts/promote_labels.py gemma $(GEMMA_RUN)

labels-remote: labels-deepseek labels-gpt

labels-deepseek:            # needs DEEPSEEK_API_KEY; billed
	$(PY) scripts/run_protocol_deepseek.py --results-dir results_deepseek
	$(PY) scripts/crosscheck_deepseek.py
	$(PY) scripts/promote_labels.py deepseek

labels-gpt:                 # needs OPENAI_API_KEY; billed
	$(PY) scripts/run_protocol_openai_gpt.py --results-dir results_openai
	$(PY) scripts/promote_labels.py gpt

## --- 4. exhibits: figures and tables from data/ (offline) -----------------------------

exhibits: figures tables

figures:
	$(PY) scripts/run_papers.py --skip-fetch                # Figures 1, A1, A2
	$(PY) scripts/reconstruct_gpt_plot.py                   # Figure 2
	$(PY) scripts/reconstruct_original_deepseek_plot.py     # Figure 3, left
	$(PY) scripts/reconstruct_gemma_plot.py                 # Figure 3, right

tables:
	$(PY) scripts/variance_diagnostics.py
	$(PY) scripts/label_instability.py
	$(PY) scripts/build_r1_comment8_table.py                # response letter, R1 comment 8
	$(PY) scripts/hardware_summary_tables.py                # README, Gemma across machines
	$(PY) scripts/build_two_runs_table.py                   # slides
	$(PY) scripts/build_prompteng_table.py                  # slides

slides-figures:
	$(PY) scripts/it_topk_figure.py
	$(PY) scripts/sentence_variants.py

test:
	$(PY) -m pytest
