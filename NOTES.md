# Replication notes: local Gemma run (2026-11-10)

Branch `run/gemma-local-2026-11-10`. Full re-run of `scripts/run_protocol_gemma.py`
(100 firms × 2 temperatures × 200 runs = 40,000 generations) in two Python
environments, compared with the outputs committed in `be9fd02` ("paper" below).

Machine: Apple M4 Max, 64 GB, macOS 27.2, Python 3.12.13. Model weights:
`unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit` at the pinned revision `6b06e97d84a3`.

## Layout

| Path | Contents |
|---|---|
| `runs/venv-latest/` | Run in `.venv`, built from `requirements.txt` on 2026-11-10 (newest releases that satisfy its `>=` bounds) |
| `runs/venv-reference/` | Run in `.venv-reference`, using the README's reference versions; everything else resolved as of 2026-07-07 |
| `runs/*/requirements-lock.txt` | Exact versions of each environment |
| `runs/venv-reference/requirements-reference.in` | Input and exact `uv pip compile` command for the reference environment |
| `runs/*/logs/` | pytest and Gemma run logs |
| `runs/*/results_gemma/` | Raw per-firm outputs |
| `runs/*/data/` | Combined CSV, regressions, t-stat figures, returns snapshot (reference only) |
| `runs/venv-latest/reanalysis/` | Analysis step only, rerun on `venv-latest`'s generations so both runs use the same day's audited Yahoo download |
| `runs/compare_runs.py`, `runs/compare_runs.log` | The three-way comparison below |

`data/gemma_*` is unchanged from `be9fd02`.

## Environments

`requirements.txt` sets only minimum versions (`>=`), and the repo has no lock file.
A fresh install therefore gets whatever is newest on the day it is built:

| Package | requirements.txt | README reference | venv-latest | venv-reference |
|---|---|---|---|---|
| mlx | `>=0.31.2` | 0.31.2 | 0.32.4 | 0.31.2 |
| mlx-vlm | `>=0.6.4` | 0.6.4 | 0.7.12 | 0.6.4 |
| huggingface_hub | `>=1.11.0` | 1.11.0 | 2.4.0 | 1.11.0 |
| transformers | `>=5.6` | — | 5.22.2 | 5.12.1 |
| numpy | `>=1.24` | — | 2.5.4 | 2.5.1 |
| pandas | `>=1.5` | — | 3.1.1 | 3.0.3 |
| statsmodels | `>=0.14` | — | 0.15.0 | 0.14.6 |
| yfinance | `>=0.2` | — | 1.8.0 | 1.5.1 |

The reference environment pins the README's three reference versions exactly. Every
other package is limited to releases before 2026-07-07, the day after mlx-vlm 0.6.4
came out on PyPI. That cutoff is an approximation: the README documents no
versions for any other package. `anthropic` is exempt from the cutoff, because
`requirements.txt` requires `anthropic>=0.120`, which did not exist then; the
Gemma pipeline does not use it.

pytest: 136 passed, 3 skipped in both environments.
Generation time: 49.8 min (venv-latest), 42.6 min (venv-reference).

## Yahoo audit

`gemma.py` now logs the UTC time, the ticker count and
`sha256("".join(sorted(tickers)))` at the start and end of each Yahoo download.
It also saves the returns used to `data/gemma_returns_snapshot.csv`.

| Download | Started (UTC) | Requested | With data |
|---|---|---|---|
| venv-reference | 2026-11-10T22:45:34 | 100, `9aad3fbd…` | 99, `dfed9d3a…` |
| venv-latest reanalysis | 2026-11-10T22:46:03 | 100, `9aad3fbd…` | 99, `dfed9d3a…` |

The two downloads returned the same 99 tickers, and returns agree to within 3e-7.
**EA** (Electronic Arts) now has no 2025 price data on Yahoo ("possibly delisted").
The paper's regressions have n = 100, so EA had data when the paper outputs were
produced. Those outputs were committed on 2026-11-05; the date of their download
was not recorded.

## Results

### Temperature 0

Classifications are identical in all three sets: every firm gets the same tone in
the paper, venv-latest and venv-reference (800 negative, 19,200 neutral; constant
across all 200 runs per firm).

The coefficient nevertheless moved from −0.135425 (paper) to −0.138624 (both runs).
**This is entirely due to EA dropping out of the Yahoo data** (n 100 → 99): the
paper's own classifications, regressed on the 2026-11-10 returns, give exactly
−0.138624.

### Temperature 1.5: same firm and run number

| Pair | Identical raw output | Identical tone |
|---|---|---|
| Paper vs venv-reference | **98.0%** | **99.8%** |
| Paper vs venv-latest | 76.7% | 98.4% |
| venv-latest vs venv-reference | 76.7% | 98.5% |

With the README's reference versions, the sampled outputs reproduce almost exactly.
With the newer libraries, about a quarter of raw outputs change. The cause of the
remaining 2% in the reference run is not identified. Candidates are the packages
that could only be matched approximately, and the different hardware (M4 Max here;
the README's timings are from an M1 Pro).

Tone counts at T = 1.5: paper 890 negative / 19,110 neutral; venv-reference
885 / 19,115; venv-latest 807 / 19,192 / 1 positive.

### Regressions at temperature 1.5

| | Mean coef | SD coef | Mean t | Share p < 0.10 | n |
|---|---|---|---|---|---|
| Paper | −0.1403 | 0.0362 | −1.071 | 5.5% | 100 |
| venv-reference | −0.1336 | 0.0336 | −0.984 | 5.5% | 99 |
| venv-latest | −0.1361 | 0.0315 | −0.976 | 4.5% | 99 |

venv-reference matches the paper's outputs better, but its mean coefficient is
further from the paper's. That gap is a mix of the EA dropout, which affects every
regression, and the few outputs that differ.

## Conclusions

1. **The weights are pinned but the runtime is not.** `requirements.txt` gives
   only lower bounds, so the README's claim of perfect reproducibility holds only if
   a replicator happens to install the reference versions. With current releases,
   about 23% of sampled outputs differ. See #23.
2. **Yahoo is not a stable data source.** A firm can disappear between the paper run
   and a replication, which changes the deterministic T = 0 result. No snapshot of the
   returns the paper used exists in the repo. See #24.

Both are filed as issues, with proposed fixes:
[#23](https://github.com/floswald/llm-randomness/issues/23) (version pinning) and
[#24](https://github.com/floswald/llm-randomness/issues/24) (Yahoo returns).
