# il-lv39-m1-m4max40c-gemma-2026-11-13T1511

- **Status:** complete
- **Code:** `main` @ `f47eba0`, no local changes
- **Machine:** Mac Studio (Mac16,9), Apple M4 Max (16-core CPU 12P+4E, 40-core GPU), 64 GB unified memory, macOS 27.2 (26B123), Python 3.12.13, MLX backend. The hostname `il-lv39-m1` is just a label. Details are in `hardware.json`.
- **Supersedes / superseded by:** n/a. This is a fresh run on `main` that replaces nothing. Earlier runs on this machine, such as `il-lv39-m1-m4max40c-gemma-2026-11-11T1306`, used pre-#37 code.
- **Reporting thread:** PR #33. [START](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6857016542), [progress](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6857137099), [finding: no MLX manifest](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6858225319), END (linked from the results PR)

## Steps

| Step | Outcome |
|---|---|
| 2 install | ok. Fresh venv, `pip install --upgrade pip`, `pip install -r requirements.txt`. mlx 0.32.4, mlx-vlm 0.7.12, transformers 5.23.0. No environment fixes were needed. |
| 3 `pytest tests/` | 138 passed, 0 failed, 3 skipped, as documented. No workaround was needed. |
| 6 `run_protocol_gemma.py` | 100/100 firms ok, exit code 0, 49m60s wall clock (2999.5 s, including the Yahoo fetch, regressions and figures). Each firm took 29.9 s on average (min 22 s, max 49 s for GIS, the longest excerpt). The first firm finished 25 s after start, including model load. Peak memory footprint was 20.6 GB (max RSS 17.2 GB). The run was wrapped in `/usr/bin/time -l` and its output written to the log instead of through `tee`. |

The weights (`unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit` @ `6b06e97d84a3`) were already in the local Hugging Face cache, so step 6 downloaded nothing.

## Results

- T=0: 100/100 firms gave a single unique answer across all 200 runs (19,200 `neutral`, 800 `negative`).
- T=1.5: 0/100 firms gave a single unique answer. The mean is 2.42 unique answers per firm and the max is 6. Most answers are `neutral`/`Neutral`/`negative`/`Negative`, plus 12 odd strings such as ` нейтральный`, `NATURELL` and `BlockUsed`.
- Regressions: at T=0 the mean coefficient is −0.1386 (SD 0). At T=1.5 the mean is −0.1361 (SD 0.0315, range −0.312 to 0.011). All 400 regressions are valid. n = 99 firms with return data, because EA has no Yahoo price data any more (known issue, #24).

## Comparisons

Raw outputs were matched on (firm, temperature, run). Each row shows how many of the 20,000 outputs per temperature are identical as strings.

| Compared with | Code | T=0 identical | T=1.5 identical |
|---|---|---|---|
| Paper, `data/gemma_200runs_2temps_combined.csv` | (canonical) | 20,000/20,000 | 15,330/20,000 (76.7%) |
| Same machine, `il-lv39-m1-m4max40c-gemma-2026-11-11T1306` | pre-#37 | 20,000/20,000 | **20,000/20,000** |
| `PCPEM52119-M4-gemma-2026-11-13` (M4, MLX) | `3ee413f` | 20,000/20,000 | 15,333/20,000 |
| `PTL11077-M1Pro10c-gemma-2026-11-13` (M1 Pro, MLX) | `3ee413f` | 19,600/20,000 | 15,168/20,000 |
| `cbsugpu06-A40-gemma-2026-11-12T1418` (CUDA, bnb 4-bit) | `155bab5` | 0/20,000 as strings; 19,400/20,000 ignoring case and whitespace | 2,673/20,000 as strings; 19,183/20,000 ignoring case and whitespace |

Between `3ee413f` and `f47eba0`, the only change to the Gemma code is in `fetch_returns`, which saves the returns CSVs. Generation is unchanged, so the raw outputs are comparable.

Takeaways:
- On this machine the run is bit-for-bit reproducible across days and commits, at both temperatures.
- At T=0 it matches the paper exactly. At T=1.5 it agrees with the paper and with the other M4 about as closely as those two agree with each other.
- The CUDA run writes capitalized labels (`Neutral`), so plain string matching undercounts agreement with it.

The T=0 regression coefficient (−0.1386) differs from the paper's (−0.1354) even though the T=0 outputs are identical. The difference comes from the return data: this run has 99 firms against the paper's 100 (#24). The same coefficient appears in `PCPEM52119-M4-gemma-2026-11-13`.

## Findings

- **No `manifest.json` on MLX.** Only the CUDA backend calls `write_manifest()`. The proposed fix was posted on [PR #33](https://github.com/floswald/llm-randomness/pull/33#issuecomment-6858225319) and is waiting for approval. The code was not changed. The same facts were recorded by hand under `manifest_substitute` in `hardware.json`.
- EA has no Yahoo return data, so the regressions use 99 firms. This is already tracked in #24.
- The progress comment projected about 40 min from the first 10 firms. The actual time was about 50 min, because firms with longer excerpts later in the run took up to 49 s each.
- Setup only: `git pull` over HTTPS failed on this machine because the macOS keychain returned error -25308. Fetching with `gh auth git-credential` as the credential helper worked.
- `main` @ `f47eba0` has a stray top-level `run/` directory (old cv-ai run records), which looks like it was committed by accident.
