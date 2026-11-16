# Citations for `slides.tex`

`slides.tex` currently has **zero** `\cite`/`\citep`/`\citet` commands and no `natbib`/`\bibliography` setup, even though several slides state specific numbers or claims lifted straight from cited work in `overleaf/MS_submission/MS_revision.tex`. This note has two parts: (1) an annotated list of the most relevant papers, with links; (2) concrete suggestions for where to add which citation in `slides.tex`, ranked by priority.

All bib keys refer to entries already in `bib.bib` — no new bib entries needed for the priority items.

---

## Part 1 — Annotated bibliography

### A. Sources of non-determinism (backs Section "Where the randomness comes from")

**`chen2024`** — Chen, Zaharia, Zou (2024), *Harvard Data Science Review* 6(2). [HDSR](https://hdsr.mitpress.mit.edu/pub/y95zitmz) · [arXiv](https://arxiv.org/abs/2307.09009)
Shows GPT-3.5/GPT-4 behavior drifted substantially between two dated checkpoints (March vs. June 2023) behind the *same* public API name. How: re-ran identical prompts across 8 tasks at both dates; the sharpest example is a prime/composite classification task where accuracy fell from 84% to 51%. **This is the exact number quoted on the "Source 2: silent model updates" slide — currently unattributed.**

**`ouyang2024`** — Ouyang, Zhang, Harman, Wang (2024/2025), *ACM TOSEM* 34(2). [arXiv](https://arxiv.org/abs/2308.02828) · [ACM DL](https://dl.acm.org/doi/full/10.1145/3697010)
Shows ChatGPT code generation is non-deterministic even at temperature 0. How: 829 problems across 3 benchmarks (CodeContests, APPS, HumanEval), 5 repeated calls each; 47.6%–75.8% of problems (depending on benchmark) produced zero identical outputs across the 5 runs.

**`he2025`** — He, H. (2025), "Defeating Nondeterminism in LLM Inference," Thinking Machines Lab. [Blog post](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
Shows *why* T=0 isn't deterministic on served infrastructure: server load makes batch size vary run to run, and batch size changes the numerics of normalization/matmul/attention kernels. How: built batch-invariant kernels and demonstrated 1,000/1,000 identical outputs under vLLM once batch-invariance is enforced — i.e., isolates batching (not hardware or weights) as the mechanism.

**`atil2024`** — Atil et al. (2024), arXiv:2408.04667, "Non determinism of deterministic LLM settings." [arXiv](https://arxiv.org/abs/2408.04667)
Shows nominally-deterministic settings (T=0 or equivalent) still produce substantial output variation. How: 5 LLMs × 8 common tasks, repeated runs under fixed settings; accuracy differences reach **15 percentage points**. **This is the exact number quoted on the "What changes the order of operations" slide — currently unattributed.**

**`li2025`** — Li et al. (2025), arXiv:2506.09501, "Understanding and mitigating numerical sources of nondeterminism in LLM inference." [arXiv](https://arxiv.org/abs/2506.09501)
Shows GPU type, GPU count, batch size, and numerical precision each independently change output by amplifying floating-point rounding differences. How: controlled inference-environment sweeps holding weights/prompt fixed, varying only the serving configuration. Good supporting cite for the "Hardware" card specifically.

**`fedus2022switch`** — Fedus, Zoph, Shazeer (2022), *JMLR* 23(120). [JMLR](https://jmlr.org/papers/v23/21-0998.html)
The Switch Transformer paper — defines the mixture-of-experts mechanics (per-token routing to a capacity-limited expert, overflow tokens dropped/rerouted) that "Source 4: expert routing" describes in plain language. Foundational/mechanism citation, not an empirical-variation citation.

**`hayes2024`** — Hayes, Shumailov, Yona (2024), arXiv:2402.05526, "Buffer Overflow in Mixture of Experts." [arXiv](https://arxiv.org/abs/2402.05526)
Shows expert-capacity overflow is not just theoretical: as a proof-of-concept adversarial attack, carefully chosen co-batched requests from *other users* change a victim prompt's output, because whether your token reaches its preferred expert depends on what else is in the batch. How: crafted batches sent to a real MoE deployment and observed the victim prompt's classification flip. **This is the direct source for the "other users' requests" claim on the "Source 4: expert routing" slide.**

**`du2025optimizing`** — Du, Yang, Welleck (2025), arXiv:2502.05234, "Optimizing temperature for language models with multi-sample inference." [arXiv](https://arxiv.org/abs/2502.05234)
Shows T=0 is not free of trade-offs — task performance under multi-sample inference is temperature-dependent, so "just set T=0" has a cost in some settings. Backs the paper's own footnote hedge on the sampling slide.

**`yang2026`** — Yang, H. C. (2026), SSRN 7083993, "Reproducible LLM based measurement depends on the serving stack." [SSRN](https://ssrn.com/abstract=7083993)
Shows locally-served open-weight models reproduce their *own* outputs far more consistently than proprietary APIs — but not perfectly: two machines loading identical weights can still disagree, and the same open model shows different consistency rates across cloud providers. Includes a financial-portfolio application where average results were stable but predicted *direction* changed for a meaningful share of firms. **This is almost word-for-word the content of the "Local is not automatically safe" slide — currently unattributed.**

### B. Related work / positioning (backs Section 1's "we complement the emerging literature" paragraph)

**`kim2026`** — Kim, A. G. (2026), working paper, University of Chicago. [Author page](https://www.alexacct.com/research) (no public PDF found yet — cite as working paper)
Shows reliance on a single LLM run can produce unstable regression coefficients and misleading statistical significance in a financial-economics setting. Argues the right fix depends on whether the model's output *is* the research outcome or merely an *input* to further analysis.

**`wang2025assessing`** — Wang & Wang (2025), arXiv:2503.16974. [arXiv](https://arxiv.org/abs/2503.16974)
Shows reproducibility of LLM output varies by task across finance/accounting applications, and that simple aggregation over repeated runs substantially improves consistency — effectively the empirical case for why this paper's own experiment repeats each prompt 200 times.

**`deKokMS2025`** — de Kok, T. (2025), *Management Science* 71(9):7888–7906. [INFORMS](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.2023.03253)
A practical how-to for using generative LLMs in accounting research (model choice, prompt engineering, construct validity). Recommends archiving prompts and raw outputs because commercial models can change or disappear — directly foreshadows this paper's reporting-standard proposal.

**`spirling2023`** — Spirling, A. (2023), *Nature* 616:413. [Nature](https://www.nature.com/articles/d41586-023-01295-4)
Normative argument for open-weight models on reproducibility/ethics grounds — the backbone for "why open weights help" claims.

**`ollion2024`** — Ollion, Shen, Macanovic, Chatelain (2024), *Nature Machine Intelligence* 6(1):4–5. [Nature](https://www.nature.com/articles/s42256-023-00783-6)
Catalogues concrete risks of proprietary/closed LLMs for research: opacity, silent change, lack of auditability.

**`palmer2024`** — Palmer, Smith, Spirling (2024), *Nature Computational Science* 4(1):2–3. [Nature](https://www.nature.com/articles/s43588-023-00585-1)
Argues researchers should be required to explicitly justify choosing a proprietary model over an open one.

### C. Reproducibility policy / infrastructure (backs Section "Practical guidance")

**`vilhuber2019`** — Vilhuber, L. (2019), *AEA Papers and Proceedings* 109:718–29. [AEA](https://doi.org/10.1257/pandp.109.718)
**`vilhuber2020`** — Vilhuber, L. (2020), *HDSR* 2(4). [HDSR](https://doi.org/10.1162/99608f92.4f6b9e67)
**`vilhuber2022`** / **`koren2022`** / **`dcas`** — Koren, Connolly, Llull, Vilhuber (2022), "Data and Code Availability Standard" / template README, Zenodo. [DOI](https://doi.org/10.5281/zenodo.7436134)
These three define the AEA/DCAS reporting infrastructure this paper's Table 2 extends to LLM-generated data.

**`fivsar2024reproducibility`** — Fišar et al. (2024), *Management Science* 70(3):1343–56. [DOI](https://doi.org/10.1287/mnsc.2023.03556)
Audited ~500 *Management Science* papers; >95% fully/largely reproduced under the post-2019 disclosure policy when data access wasn't an obstacle — the baseline this paper's LLM-specific gap sits against.

**`loch2025reinforcing`** — Loch, C. (2025), *Management Science* editorial 71(9). [DOI](https://doi.org/10.1287/mnsc.2025.editorial.v71.n9)
Announces MS's Cascad third-party verification partnership — directly relevant since this is an MS submission and the talk audience includes journal-adjacent people.

**`christensen2018`** — Christensen & Miguel (2018), *JEL* 56(3):920–80. [AEA](https://doi.org/10.1257/jel.20171350)
Survey establishing the pre-LLM baseline: publication bias, low replication rates, and what disclosure/pre-registration have fixed so far in economics.

**`perignon2019`** — Pérignon et al. (2019), *Science* 365(6449):127–8. [DOI](https://doi.org/10.1126/science.aaw2825)
**`perignon2024a`** — Pérignon, C. (2024), *HDSR* 6.2. [HDSR](https://hdsr.mitpress.mit.edu/pub/nqwl2udq)
**`perignon2024b`** — Pérignon et al. (2024), *Review of Financial Studies* 37(11):3558–93.
The Cascad-certification and reproducibility-testing line: `perignon2024b` in particular ran 1,000 reproducibility tests across 168 teams and got exact reproduction only 52% of the time — useful context for "conventional pipelines already reproduce imperfectly" claims.

### D. Illustration design (backs the sentiment-regression experiment)

**`tetlock2008more`** — Tetlock, Saar-Tsechansky, Macskassy (2008), *Journal of Finance* 63(3):1437–67. [DOI](https://doi.org/10.1111/j.1540-6261.2008.01362.x)
Shows the fraction of negative words in firm-specific news forecasts low earnings and predicts a brief return underreaction — the origin methodology for regressing returns on text-derived sentiment.

**`loughran2011liability`** — Loughran & McDonald (2011), *Journal of Finance* 66(1):35–65. [DOI](https://doi.org/10.1111/j.1540-6261.2010.01625.x)
Shows generic (e.g., Harvard) negative-word dictionaries misclassify ordinary 10-K vocabulary as negative; builds a finance-specific word list. The direct precedent for scoring *10-K* tone specifically, which is what this paper's LLM prompt does.

---

## Part 2 — Suggested insertions into `slides.tex`

Mechanical prerequisite: `slides.tex` has no `\usepackage{natbib}` and no `\bibliography` command. Add, near the other `\usepackage` lines:

```latex
\usepackage{natbib}
\bibliographystyle{apalike}   % or informs2014, to match the paper
```

and at the end, before `\end{document}`, either a full `\bibliography{bib}` (renders a References frame automatically in beamer) or a manual "Backup: references" frame in `\tiny`/`\scriptsize` font listing only the cited works — the latter is more common in beamer talks since bibtex-generated reference frames can look cluttered. Given only ~10–15 works will be cited, I'd manually curate a references frame.

### High priority — bare claims currently uncredited

These slides state a specific number or finding as if self-evident; a reader (or the paper's own co-authors skimming the deck) can't trace it back. Fixing these is cheap and closes a real gap.

1. **"Source 2: silent model updates"** (`slides.tex:350`) — after *"Reported accuracy on one prime number task fell from 84 to 51 percent within three months."* add `\citep{chen2024}`.

2. **"What changes the order of operations"** (`slides.tex:391`) — two separate additions:
   - after *"Evidence: repeated code generation differs even at $T=0$."* add `\citep{ouyang2024}`.
   - after *"Accuracy gaps across runs reach 15 percentage points."* add `\citep{atil2024}`.

3. **"Source 4: expert routing"** (`slides.tex:421`) — in the "The consequence" block, after *"Two identical prompts can therefore receive different answers."* add `\citep{hayes2024}`. Optionally also `\citep{fedus2022switch}` on the opening sentence introducing MoE mechanics.

4. **"Local is not automatically safe"** (`slides.tex:471`) — after *"Even so, two machines loading the same weights can disagree. The same open model varies across cloud providers."* add `\citep{yang2026}`.

5. **"Experimental design"** (`slides.tex:494`) — *"A classic sentiment regression, in the spirit of Tetlock and Loughran."* is a direct academic name-drop with no formal citation. Change to `\citet{tetlock2008more}` and `\citet{loughran2011liability}` (or `\citep{}` if you don't want the names spelled out twice).

### Medium priority — strengthens mechanism/positioning slides

6. **"What changes the order of operations"** (`slides.tex:391`) — the "Server load" / "Hardware" three-card block is essentially `he2025`'s finding (batching breaks numerical invariance). Add `\citep{he2025}` as a source line under the cards, and optionally `\citep{li2025}` specifically on the Hardware card.

7. **New "Related work" frame** — currently the deck has *zero* related-work presence, unlike the paper (which has a full paragraph citing `kim2026`, `wang2025assessing`, `deKokMS2025`). For a conference talk this matters for Q&A defense ("hasn't this been done before?"). Suggest inserting a short frame between "Central thesis" (line 270) and the "Where the randomness comes from" section (line 284), three bullets:
   - `kim2026` — single-run instability in financial economics.
   - `wang2025assessing` — reproducibility varies by task; aggregation helps.
   - `deKokMS2025` — practical accounting-research framework; recommends archiving prompts/outputs.

8. **"Local is not automatically safe"** (`slides.tex:471`) — opening bullet *"Local execution of open weights gives the strongest control."* could carry `\citep{spirling2023}` as the normative backing.

### Low priority — optional, matches the paper's Section 5 more than it matters for a talk

9. **"Two places to report"** (`slides.tex:619`) — one light citation acknowledging this extends existing infrastructure: `\citep{vilhuber2019,vilhuber2022,koren2022}`.

10. Given the audience and venue (talk is *for* an AI-for-Econ/Finance conference, but the underlying paper targets *Management Science*), `fivsar2024reproducibility` and `loch2025reinforcing` are worth a mention on the "How a data editor verifies" frame (line 673) if you want to tie the guidance concretely to MS's own Cascad partnership — skippable if you'd rather keep that frame generic.

I would **not** try to cram `christensen2018`, `perignon2019/2024a/2024b` into the slide text itself — those support the paper's policy-landscape paragraph, not anything a 40-minute talk's slides assert as a standalone claim. If you want them findable, put them on the backup references frame only, uncited inline.
