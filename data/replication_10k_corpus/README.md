# 10-K corpus reproduction -- data seed

The code that builds the corpus from this seed now lives in
`src/llm_randomness/filings/` (fetch + extraction) and `scripts/build_10k_corpus.py`
(the driving CLI + the mechanical presence-flag/token-count/subset steps). See the
main [README.md](../../README.md#10-k-corpus-reproduction-optional) for how to run it,
what it produces, and the reproducibility notes (deterministic re-fetch, pinned token
counts, the presence-flag reconstruction's 497-filing ground truth).

This directory now holds only the one required input:

```
data/
  sp500_constituents.csv     seed: the firm list (not a corpus output)
```

Everything else under `data/` here (`full_filings/`, `item1a_excerpts/`,
`item1_and_item1a_excerpts/`, the manifest and log CSVs) is produced by running
`scripts/build_10k_corpus.py` from the repo root -- none of it is shipped.
