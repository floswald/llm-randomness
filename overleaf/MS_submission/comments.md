Associate Editor Comments to Author:

We received reports on this Discussion Paper submission from two reviewers who are well versed in empirical research using LLMs.

Both reviewers consider the topic important and support the practical recommendations. R1 sees the proposed reporting and verification framework as a useful contribution, but asks for more direct engagement with current practices such as the Management Science reproducibility policy. The reviewers differ in their views of the empirical illustration: R1 considers the regression example well chosen, whereas R2 questions the choice of sentiment analysis and the relevance of the findings for larger applications. Both ask for a clearer assessment of the practical importance of the observed variation. R2 additionally emphasizes that exact replication is not always the main objective, and points out that human coding as an alternative benchmark is also noisy.

Based on my own reading and the reviewer reports, I think that for those who are familiar with working with LLM, the main points (LLM outputs vary and temperature zero is insufficient for reproducibility, LLM deployment matters, prompts/outputs should be archived) are not news, and the paper acknowledges that they have been made before. But in their combination these points may be helpful for empirical researchers who are (yet) unfamiliar with working with LLMs. For them, an explanation of why familiar reproducibility/replicability practices can fail, and guidance on how to deal with them in reporting, is very useful. I consider this the primary contribution for this Discussion Paper submission. An important secondary audience are editors, reviewers, data editor, and possibly other “reproducibility checkers” at journals or in the community, who will also benefit from guidance to deal with intrinsic LLM randomness.

With this in mind, I would ask the authors to focus in their revision on the following points:

- Following R1, Section 5 should explain what the proposed framework adds to the current policies such as the Management Science reproducibility policy and policies at other INFORMS journals. That is the “discussion” this “discussion paper” is contributing to. Importantly, the authors should translate their conceptual arguments into concrete guidance on what researchers should report about the variability of LLM-generated measurements and its effect on their empirical conclusions, what editors and reviewers should assess, and what data editors should verify. (Ideally, the empirical illustration should demonstrate how these recommendations would be implemented in practice.) This would be the main contribution of the paper.

- I think the interpretation of Figure 2 is not fully correct. That 5% of draws are below a critical value of a two-sided 10% test does not establish false positives or an inflated Type I error: the true coefficient is unknown, and the repeated draws hold the company sample fixed. So the result rather represents some sensitivity to annotation randomness. More generally, I think you should conceptually better distinguish between replication and sensitivity assessments. In particular, the proposed second verification approach in Section 5.2 should distinguish between checking whether regenerated estimates are consistent with the original distribution (replication) and assessing whether the substantive conclusions are robust to variability in LLM outputs (robustness). These are not the same.

- The empirical illustration should make the size/extent of variation clearer, e.g., using R1’s suggested diagnostics (coefficient variation relative to within-run standard errors, agreement across repeated classifications).

- As R2 points out, also conventional measurements such as using human coders are noisy. The distinction between reproducibility and valid measurement should be incorporated. This requires a discussion of validation against human judgments and of tasks where variation is deliberately sought, not necessarily a new validation study.

- In Table 2, the variability report is marked as “good to have”, but the second verification approach in Section 5.2 depends on that information. Shouldn't it then be a requirement, at least for studies where LLM-generated measurements are central to the empirical findings?

- I think the current level of the paper is broadly accessible, as it should be. However, the attention to details is a bit uneven. There are careful explanations of tokens and temperature, while API access, open weights, system messages, and the server environment are not well-defined or introduced. On the other hand, the extended discussion of floating-points could be substantially shortened.

- I think there are two other papers which are not yet cited but should be discussed:
-- Joe Higton, Joshua A. Tucker, Christopher Barrie , “Request routing services undermine the reproducibility of open weight LLMs”. That paper provides a nice discussion of hosted open-weight models and within- and between-provider variability and its consequences.
-- Feuerriegel et al., “A reporting checklist for large language models in behavioural science”, Nature Human Behaviour 10, 2026, 1182–1186. That paper also discusses documentation of model identifiers, access routes, parameters, and prompts/code.

- I assume that in a replication package, the authors will apply their own reporting standard to their study, including exact configurations, local software/hardware, request ordering, costs and handling of failed responses.

- R1 proposes a comparison across local configurations. R2 suggests additional applications, larger samples, and a survey of reporting practices. In general I think such additions could strengthen a paper, but not necessarily a “Management Science Discussion Paper” with its limited focus and purpose. So I would not make these additional analyses a requirement. (You should though acknowledge the limitations which these suggestions address, without substantially expanding the length of the paper.)

------------

Reviewer 1 Comments:

I enjoyed reading the paper. It takes a technical problem that is important for empirical research and explains it in a way that is accessible to a broad Management Science audience and useful for helping improve code and data policies of journals including MS.

A few suggestions for revision:

- Make the empirical illustration more informative. Current results show that variability exists, but the paper could do more to help readers understand its practical importance and what exactly drives it.

- It would be useful to test whether outputs remain the same across different local configurations.

- Engage more directly with the current MS reproducibility policy. The paper could distinguish more clearly between what existing rules already cover and what is genuinely missing for LLM-generated data. This would make the policy contribution sharper and more useful to the journal and community in general.

Additional Questions:
Please provide a short summary of what you see as the key argument in the paper.: The paper argues that data produced by large language models should be treated as draws from a distribution rather than as fixed measurements. It lists four sources of run-to-run variation (deliberate sampling, silent model updates behind unchanged model names, non-deterministic ordering of floating-point operations under server-side batching and heterogeneous hardware, and mixture-of-experts routing that depends on co-batched requests) and argues that only the first is removed by setting temperature to zero. It follows that exact reproduction is generally unattainable through proprietary APIs, while local execution of open-weight models can achieve it only if the entire stack is documented and preserved. An illustration classifies the tone of 10-K excerpts for 100 S&P 500 firms, repeats the classification 200 times, and traces the resulting variation into the t-statistic of a returns-on-sentiment regression. The paper closes with a two-part reporting standard separating what belongs in the article from what belongs in the replication package, plus guidance for journal data editors built around two checks, namely, reproduction from archived raw outputs and regeneration from archived prompts.

Research question and contribution: Is the question clear? Is it important (why/why not)? What contribution does answering the question represent? Is it significant or incremental?: The question is well posed and timely. Many existing standards (including Management Science code and data policy) were developed before widespread use of LLM-generated data. The paper clarifies "mechanical" sources of non-determinism, which could be useful for researchers interested in the journal and editors.

The contribution is more consolidative than original. The individual mechanisms are known in ML literature (e.g., Ouyang et al., He, Hayes et al., all cited), and the reproducibility implications have been raised by de Kok (2025), Wang and Wang (2025), and Kim (2026), all cited. The synthesis the paper provides, the taxonomy of controllable and uncontrollable sources in Table 1, and Table 2 together with the two-check framework in Section 5.2 are meaningful contributions. The suggested framework, with reproduction from deposited outputs as the primary check and regeneration from prompts as a secondary check, is a useful idea that is potentially implementable by a data editor.

Method: Is the method used well justified for the question? Is the method applied convincingly (if not, why not)? Does it produce convincing/robust results that answer the question?: The returns-on-sentiment regression is well chosen for the illustration. Two additions to this analysis could be useful:

- Reporting the standard deviation of the coeficient estimate across the 200 runs relative to the mean within-run standard error, together with firm-level agreement rates across runs, and saying how far apart the four distinct DeepSeek values at T=0 actually are. This would help readers assess the practical importance of the 5% finding given the relatively weak underlying estimate.

- The Gemma result establishes only that one configuration is internally deterministic, on (probably) a single-stream, single-device setup, while the paper's own argument implies that determinism should break when the batch size, inference library, precision, quantization, or device changes. Running the same model under a few such configurations, and showing that each is internally deterministic while the configurations disagree with one another, would help substantiate the central claim of Section 3.5 and also avoide leading the readers to conclude that open weights solve the problem.

- Also, since the authors rightfully recommend logging model identifiers and provider fingerprints on every call, was the identifier constant across the runs reported? In general, some more diagnostics for the data they present could help demonstrate the issues discussed.

Potential impact: Do the results have relevant managerial or policy implications that are potentially important (not necessarily directly, but possibly through a translation), or does the method itself represent a significant innovation? What are the implications? Are they novel and/or significant?: Potential impact is through its capacity to improve editorial policy, which is substantial. For instance, Table 2 and Section 5.2 can be useful to create checklists, and journals could adopt the "must have" suggestions such as model identifier plus query date, verbatim machine-readable prompts, complete generation parameters, and all raw outputs before post-processing.  Archived raw outputs are most valuable. One caveat is that the recommendations of the paper sound like they are relevant for a certain select models of today or current models in offer for general public. Some guidance about how to avoid writing up guidelines that potentially become obsolete soon due to tech developments or market dynamics, or not relevant for tools some researchers use (e.g., many NLP tools are not necessarily related to LLMs) could be useful.

Writing: Is the paper written at a level of clarity, articulation, logic, and exposition that is appropriate for a major journal?: The exposition is clear, well organized, and suits the readership of the journal. Some specific comments:

- The opening of Section 3 calls pre-softmax quantity a score, which is fine, then “logits” are equated with scores, and then "logit score" is used.

- V is not clear. How are candidates determined?

- Ouyang et al. (2024) document that greedy decoding fails to reproduce identical outputs, and they state explicitly that the cause remains unsettled, listing floating-point behavior, unreliable GPU computation, and sparse mixture-of-experts routing as competing hypotheses without adjudicating. Placing the citation at the close of Section 3.3 implies that they attribute the effect to arithmetic ordering.

- Section 3.1 describes greedy decoding as always taking the highest-scoring token, so the residual randomness at zero temperature in Section 3.3 reads contradicting.

- p. 9, line 19, "this issue". It’s not clear which.

- p. 8, lines 22-23, “.., but it …" —> “which” is less ambiguous.

- Subsection 3.5: Stating early on that the section sorts the sources by whether the researcher can act on them, and that Table 1 records that sorting, would make reading easier.

- p. 12, line 29 "These systems" Rather something like: "These standards" or "These policies and templates"

- p. 12, line 18: Not clear why we focus on Econ here.

- It would help to note that providers differ in whether T=0 triggers true argmax decoding or merely a very small temperature, which is materially different.

- Section 3.1 says OpenAI has disabled the temperature setting for that model, and Section 4.1 refers to a nonzero default temperature, which implies that a default exists but is not settable. Is it known, or what is known about this? A clarification could help.

- Provider-specific info should be dated with reference to documentation. Also, why talk about Opus 4.8 when Opus 5 is the current model in that line? Also, it makes sense for the claim that Fable’s underlying weights or safety guardrails were silently changed in result of the event pointed is substantiated with a reference.

- Ollion et al. (2024) and Palmer et al. (2024) appear in the reference list but not cited in the paper.

- He (2025) is a laboratory blog post. They give information on how to cite it at the source.

Do you have any other important comments about the paper?: - Section 5 could engage more directly with the current Management Science policy. Fišar et al. (2024) is highly relevant, but the policy itself, revised in April 2026, should also be cited and dated. The paper acknowledges that existing standards address provenance generally, but it could explain more clearly what remains missing specifically for LLM-generated data. In particular, the current policy already requires information on how data were collected through AsCollected, and some items in Table 2, such as prompts and raw outputs, may already fall under existing rules on code, configuration files, and raw data. The paper could therefore clarify what the current policy already covers, how it might be extended with minimal burden, and what is genuinely new for LLMs.

- As mentioned above, why not exemplifying how reporting could be done concretely via the illustration by reporting what is suggested to report? This could help readers visualize how a best practice would look like and how helpful it would be.

--------------------------------

Reviewer 2  Comments:

Short summary: This paper discusses why the outputs of large language models (LLMs) are not perfectly deterministic even in cases when you set the temperature to zero. Furthermore, as they comment in the paper, some models from the frontier labs do not even allow the researcher to specify the temperature in the API calls. They then do an experiment with a sentiment analysis of 10-K filing excerpts from 100 firms. Then they regress returns on the sentiment score derived by the LLM and calculate the distribution of t statistics from 200 different LLM calls. They also do this separately for three different models. For the OpenAI model without temperature control, the distribution of t-statistics is quite wide, reflecting the randomness in output due to the non-zero temperature. For DeepSeek and Gemma-4 models, the distributions are either very narrow (DeepSeek) or deterministic (Gemma-4) when the temperature is set to zero. They then document practical guidance and what to include in the paper and in the replication package in terms of documentation.
Assessment and comments: I think this was a good paper on an important topic. I agree with all of the recommendations by the authors. That said, I have a few comments on potential limitations.

First, I think the sentiment analysis example was a bit of a strange one. This is not a typical task for an LLM as sentiment analysis is a task where a machine learning classifier could be used equally well. LLMs are a better choice for tasks where better contextual understanding is needed. It would have been nice to include more applications that exploited LLMs for more judgement-based tasks at which they really excel. I was also curious how much of a problem it would be with larger sample sizes, as LLMs typically are employed to leverage large-scale applications (not to do a sentiment analysis of 100 company reports). It seems reasonable to expect small deviations due to randomness (in cases where the temperature is set to zero) to be not very important in large samples.

Second, it is also not necessarily the case that the researcher should want or seek perfect replication of the results. For many tasks for which LLMs are employed (e.g. annotation of qualitative data), the alternative in the past was human classification of the data, typically done by human research assistants (RAs). This was also not perfectly replicable, but the solution in these cases was usually to have two independent coders and show that the judgements were reasonably well correlated. This is also the case with LLMs, where best practice generally is to only scale the LLM pipeline after it has been vetted through a high agreement rate with human judgement. This perspective is completely missing from the paper.

Third, regarding non-zero temperature, this also very much depends on the task. In a simulation exercise, some temperature might be needed to generate more fluid responses, e.g. if simulating human responses in surveys or interviews. The point is really not to create a perfectly replicable pipeline, but to generate meaningful variation. Replicability is a plus to be sure, but it is not the only (or sole) objective. That said, all else equal, I fully agree with all the comments the authors make, but I think it is fairly standard practice to only use the models with a zero temperature when the LLM output is e.g. used in a regression as in the example included in the paper. It would be nice to actually survey previous applications and document how often authors fail to disclose the model and give sufficient context for replication and also where they sometimes deviate from a zero temperature benchmark.