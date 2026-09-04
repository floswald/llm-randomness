# Gemma prompt-engineering experiment — findings

**Setup.** Paper's sentiment-on-10-K protocol, Gemma-4-26B-A4B local, pinned
weights. Task held fixed; only the prompt varies:

| | prompt |
|---|---|
| **P0** | paper's verbatim prompt (baseline) |
| **P1** | P0 + rigid output contract ("exactly one word, lowercase, nothing else") |
| **P2** | P1 + explicit positive/negative/neutral rubric |
| **P3** | P2 + 3 synthetic few-shot examples |

100 firms (99 with 2025 returns; EA delisted). Temperature 0.0 (5 runs, checked
deterministic) and 1.5 (200 runs). One OLS of 2025 return on digitized tone per
run. Sentiment-token log-probabilities recorded once per (firm, prompt).

## Result 1 — a tighter *output contract* helps; a *semantic* intervention hurts

At T = 1.5, label churn across the 200 runs:

| prompt | K (firms ever disagreeing) | k (typical run off majority) | pairwise run agreement | mean logit margin |
|---|---|---|---|---|
| P0 | 25 | 0.98 | 98.3% | 11.9 |
| **P1** | **12** | **0.71** | **98.8%** | **14.3** |
| P2 | 34 | 2.86 | 96.1% | 9.7 |
| P3 | 61 | 6.88 | 90.2% | 8.2 |

P1 roughly **halves** churn and produces the **sharpest** answer distribution.
P2 and P3 make things **worse** on every axis — the rubric and (especially) the
examples pull the model off its default and it becomes genuinely less certain.

## Result 2 — the mechanism is the one in Section 3, measured directly

Within every prompt, the firms that churn are the firms with a **small
sentiment-token logit margin**:

| prompt | corr(logit margin, per-firm churn) |
|---|---|
| P0 | −0.54 |
| P1 | −0.58 |
| P2 | −0.73 |
| P3 | −0.73 |

A sharper prompt widens the margin between the leading candidate tokens, so
sampling has less room to flip the label. Prompt quality acts on the same
knob as temperature — it does not remove any source of randomness.

## Result 3 — a "better" prompt is a *different measurement*

At T = 0.0 (deterministic — every run identical), the downstream t-statistic
still moves with the prompt:

| prompt | t (deterministic) | % of T=1.5 runs significant at 90% |
|---|---|---|
| P0 | −1.008 | 8.0% |
| P1 | −1.008 | 7.5% |
| **P2** | **+0.032** | **0.0%** |
| P3 | −1.451 | 5.0% |

The P2 rubric **flips the sign** of the tone coefficient and kills all
significance. Two defensible prompts, opposite conclusions, both perfectly
reproducible. This is a researcher degree of freedom, not noise — it
strengthens the "prompts are code, archive them" recommendation.

Few-shot (P3) additionally imports the examples' bias: label counts shift from
P0's 0 positive / 19,129 neutral / 869 negative to 12,363 / 6,084 / 1,542.

## Takeaway for the paper

- **P0→P1** is the clean, recommendable lever: a strict output format is free
  and genuinely reduces variation (via confidence concentration — Gemma's parse
  failures were already ~0 at P0, so this is not a parsing rescue).
- **P2/P3** are the cautionary tale: semantic prompt engineering changes what is
  being measured, can *raise* run-to-run instability, and can move a headline
  estimate across the significance threshold at fixed temperature.

Files: `summary.csv`, `logit_margin_by_prompt.csv`, `per_firm_margin_churn.csv`,
`tstat_grid.pdf`, `margin_vs_churn.pdf`. Raw per-firm outputs:
`results_gemma_prompteng/` (local only — copy to the shared protocol-data folder).
