# PCPEM52119-M4-gemma-2026-11-13

- **Status:** complete
- **Code:** `main` @ `3ee413f`, no local changes
- **Machine:** Mac mini (`Mac16,10`), Apple M4 (base, 10-core: 4P+6E), 32GB unified memory, macOS 15.7.9. Full specs in `hardware.json`.
- **Supersedes / superseded by:** n/a
- **Reporting:** not posted to PR #33/#25 by explicit instruction -- this README and the results PR are the only record of this run.

## Steps

| Step | Outcome |
|---|---|
| 2 install | fresh venv, Python 3.12.16 (installed via Homebrew, since system Python was 3.9.6), `pip install -r requirements.txt`. Full package list in `pip-freeze.txt`. |
| 3 `pytest tests/` | passed cleanly (MLX present, so the two MLX-marked test files run rather than need `--ignore`). See `step3-pytest.txt`. |
| 6 `run_protocol_gemma.py` | 100/100 firms ok, exit 0, 3h06m35s wall clock (09:41:46Z-12:48:21Z). |

## Results

- **T=0:** 100/100 firms returned a single unique answer across all 200 runs (fully deterministic at this config).
- **T=1.5:** 0/100 firms had a single unique answer; mean 2.42 unique answers per firm, max 5. A handful of runs produced non-English or garbled strings (observed: Russian, Vietnamese, Telugu-script fragments) -- expected long-tail behavior of T=1.5 sampling on a multilingual model, not a bug; `digitize_sentiment`'s substring/fuzzy-match fallback still assigns all of them a numeric tone.
- **Regressions:** 400/400 (temperature, run) pairs produced a valid regression; 99/100 firms have return data (EA has no Yahoo data, consistent with every other machine). Mean coefficient -0.138624 (SD 0) at T=0.0, -0.133536 (SD 0.0351) at T=1.5.

## Comparisons

Share of raw outputs identical to (case-normalized, exact string match):

| Compared with | T=0 | T=1.5 |
|---|---|---|
| Paper (`data/` @ `3ee413f`) | **100.0%** | 98.37% |
| MLX, M4 Max (`il-lv39-...-T1306`, `37c1fa3`) | **100.0%** | 98.31% |
| MLX, M1 Pro (`PTL11077-...-2026-11-13`, PR #38) | 98.0% | 97.59% |
| CUDA, A6000 (`cbsugpu10-...-T1418`, `37c1fa3`) | 97.0% | 95.89% |
| CUDA, A40 (`cbsugpu06-...-T1418`, `37c1fa3`) | 97.0% | 95.90% |
| CUDA, 2x RTX3060 (`cv-ai-...-T1257`, `37c1fa3`) | 96.0% | 95.60% |

At T=0, this run is **byte-identical** to the paper and to the M4 Max run -- zero disagreement across 20,000 calls each. Combined with the A40-vs-A6000 100% match already found on CUDA, this is now the second within-backend, cross-chip-tier pair (base M4 vs M4 Max here; Ampere A40 vs Ada A6000 there) to show zero T=0 divergence -- divergence in this campaign tracks the MLX-vs-CUDA backend split (different quantization, #27) and occasional near-tied-logit instability (e.g. the NSC/VRSN disagreement in the M1 Pro run), not chip generation or tier within a backend.

## Findings

One operational note, not a code or data finding: the Claude Code session driving step 2/3/6 was running directly over an SSH connection (no `nohup`/`tmux`), and was killed by an SSH disconnect that happened after step 6 had already finished (exit 0, all output files present) but before this run's git commit / results-PR step. The run itself was unaffected -- resumed and finished entirely unattended. A second Claude Code session, run remotely from floswald's laptop over SSH, completed only the bookkeeping (this README, the provenance commit, and the results PR) against the already-complete output. No code changes, no environment fixes needed otherwise.
