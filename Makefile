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

PY ?= python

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
	$(PY) scripts/download_models.py

download-openalex: # needs OPENALEX_API_KEY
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

labels-deepseek: # needs DEEPSEEK_API_KEY
	$(PY) scripts/run_protocol_deepseek.py --results-dir results_deepseek
	$(PY) scripts/crosscheck_deepseek.py
	$(PY) scripts/promote_labels.py deepseek

labels-gpt: # needs OPENAI_API_KEY
	$(PY) scripts/run_protocol_openai_gpt.py --results-dir results_openai
	$(PY) scripts/promote_labels.py gpt

## --- 4. exhibits: figures and tables from data/ (offline) -----------------------------

exhibits: figures tables

figures:
	$(PY) scripts/run_papers.py --skip-fetch
	$(PY) scripts/reconstruct_gpt_plot.py
	$(PY) scripts/reconstruct_original_deepseek_plot.py
	$(PY) scripts/reconstruct_gemma_plot.py

tables:
	$(PY) scripts/variance_diagnostics.py
	$(PY) scripts/label_instability.py
	$(PY) scripts/build_variance_diagnostics_table.py
	$(PY) scripts/hardware_summary_tables.py
	$(PY) scripts/build_two_runs_table.py
	$(PY) scripts/build_prompteng_table.py

slides-figures:
	$(PY) scripts/it_topk_figure.py
	$(PY) scripts/sentence_variants.py

test:
	$(PY) -m pytest
