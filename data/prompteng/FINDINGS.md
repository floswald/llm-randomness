# Gemma prompt-engineering experiment — findings

**Setup.** Paper's sentiment-on-10-K protocol, Gemma-4-26B-A4B local, pinned
weights. Task held fixed; only the prompt varies:

| | prompt |
|---|---|
| **P0** | paper's verbatim prompt (baseline) |
| **P1** | P0 + rigid output contract ("exactly one word, lowercase, nothing else") |
| **P2** | P1 + explicit positive/negative/neutral rubric, placed *after* the excerpt |
| **P2b** | P2's rubric placed *before* the excerpt, no examples (isolates instruction position) |
| **P3** | rubric before the excerpt + 3 synthetic few-shot examples |

100 firms (99 with 2025 returns; EA delisted). Temperature 0.0 (5 runs, checked
deterministic) and 1.5 (200 runs). One OLS of 2025 return on digitized tone per
run. Sentiment-token log-probabilities recorded once per (firm, prompt).

> **Why 5 runs at T=0 (the paper's Figure 3 right used 200).** On pinned local
> weights T=0 is greedy argmax and genuinely deterministic. Across all
> (firm × prompt) cells that is 2,500/2,500 identical-output confirmations here;
> 5 runs per cell is a determinism check, not a distribution estimate.

## Result 1 — output contract helps; everything semantic hurts, and *position* hurts most

T = 1.5, across the 200 runs:

| prompt | K (firms ever disagreeing) | k (typical run off majority) | pairwise run agreement | mean logit margin | T=0 point estimate (t) |
|---|---|---|---|---|---|
| P0 | 25 | 0.98 | 98.3% | 11.9 | −1.008 |
| **P1** | **12** | **0.71** | **98.8%** | **14.3** | **−1.008** |
| P2 | 34 | 2.86 | 96.1% | 9.7 | +0.032 |
| P2b | 55 | 4.82 | 92.7% | 8.7 | −0.502 |
| P3 | 61 | 6.88 | 90.1% | 8.2 | −1.451 |

- **P1 halves churn and sharpens the margin, at zero cost to the estimate** —
  P0 and P1 give the *identical* deterministic answer (labels 0/480/20,
  t = −1.008). P1 moves only the variance (t_sd 0.376 → 0.253).
- **The P2 → P3 degradation is mostly instruction position, not the examples.**
  P2b — same rubric as P2, just moved ahead of the 7K–40K-token excerpt, no
  examples — already carries almost the whole hit: K 34 → 55, agreement
  96.1% → 92.7%, and the positive-label count jumps from 2,351 to 13,880 (see
  Result 3). Adding the few-shot examples on top (P2b → P3) only nudges churn
  55 → 61. If anything the examples slightly *moderate* the positive skew
  (P3 pulls neutral back from 4,819 to 6,084) because one example each is
  neutral and negative.
- Takeaway: with a long document between the instruction and the answer,
  **where the rubric sits matters more than what it says.** Prompt *layout* is
  itself a researcher degree of freedom.

## Result 2 — the mechanism is the one in Section 3, measured directly

Within every prompt, the firms that churn are the firms with the smallest
sentiment-token logit margin:

| prompt | corr(logit margin, per-firm churn) | mean per-firm churn |
|---|---|---|
| P0 | −0.54 | 0.010 |
| P1 | −0.58 | 0.007 |
| P2 | −0.73 | 0.029 |
| P2b | −0.66 | 0.048 |
| P3 | −0.73 | 0.069 |

A sharper prompt widens the gap between the leading candidate tokens, so
sampling has less room to flip the label. Prompt quality (wording *and* layout)
acts on the same knob as temperature — it removes no source of randomness.

## Result 3 — a "better" prompt is a *different measurement*

At T = 0.0 (deterministic — every run identical) the point estimate still moves
with the prompt, from **−1.451 (P3) to +0.032 (P2)**:

| prompt | T=0 tone-coeff. t | labels pos / neu / neg (of 20,000) | % of T=1.5 runs significant at 90% |
|---|---|---|---|
| P0 | −1.008 | 0 / 19,129 / 869 | 8.0% |
| P1 | −1.008 | 24 / 19,239 / 735 | 7.5% |
| P2 | +0.032 | 2,351 / 16,908 / 739 | 0.0% |
| P2b | −0.502 | 13,880 / 4,819 / 1,293 | 0.0% |
| P3 | −1.451 | 12,363 / 6,084 / 1,542 | 5.0% |

No prompt yields a deterministic estimate significant at 90% (P0's own
|t| = 1.008 < 1.645). What the prompt changes is the *center* of the T=1.5
distribution, and hence how much of its tail crosses the threshold — 8% down to
0% and back to 5%. The rubric moved ahead of the excerpt (P2b) swings the model
hard toward "positive" and roughly halves the size of the deterministic
estimate. Two defensible prompts, both perfectly reproducible, opposite
conclusions. This is a researcher degree of freedom, not noise — it strengthens
the "prompts are code, archive them" recommendation.

## Takeaway for the paper

- **P0→P1** is the clean, recommendable lever: a strict output format costs
  nothing, leaves the point estimate untouched, and roughly halves run-to-run
  instability (confidence concentration — Gemma's parse failures were already
  ~0 at P0, so this is not a parsing rescue).
- **P2 / P2b / P3** are the cautionary tale: semantic prompt engineering — and
  in particular *where* the instruction sits relative to a long document —
  changes what is being measured, *raises* run-to-run instability, and shifts a
  headline estimate at fixed temperature.

Files: `summary.csv`, `logit_margin_by_prompt.csv`, `per_firm_margin_churn.csv`,
`tstat_grid.pdf`, `margin_vs_churn.pdf`. Raw per-firm outputs:
`results_gemma_prompteng/` (local only — copy to the shared protocol-data folder).
