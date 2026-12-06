# Low-false-alarm ambiguity detection with small cross-encoders over many candidates

Scope note: ~18 web searches (snippet-level; most full papers not opened). Items marked [UNVERIFIED] come from a README, blog or snippet and were not checked against the paper. Several 2026 arXiv ids appeared in search results; I could not independently confirm them.

## 1. Multiple-testing / max-over-candidates: calibration, set-wise scoring, conformal risk control, selective classification

### Takeaway
No paper found that studies "flag if any of N candidate pairs fires" directly. The nearest tools are (a) post-hoc calibration (temperature scaling is cheap but does not change ranking), (b) Learn-then-Test (LTT) / conformal risk control (CRC), which treat threshold choice as multiple testing and can bound an FDR-type risk with finite-sample guarantees, and (c) set-wise cross-encoders that let candidates see each other. Back-of-envelope: with per-pair FPR p and N independent candidates, question-level FPR is about 1-(1-p)^N (1% x 20 -> ~18%; 2% x 60 -> ~70%), so the threshold must be set on the max-score statistic, not per pair.

### Cited Findings
- LTT frames risk control as multiple testing over candidate thresholds; finite-sample, high-probability guarantees; fixed-sequence testing selects a lambda controlling FDR risk; multi-label example tunes lambda so predicted label set has controlled FDR — [Angelopoulos et al., LTT, arXiv 2110.01052](https://arxiv.org/pdf/2110.01052v4)
- CRC controls the expected value of any bounded loss (guarantee in expectation, typically tighter than LTT's high-probability bound) — summarized in [Two-stage Risk Control for ranked retrieval, arXiv 2404.17769](https://arxiv.org/html/2404.17769v3)
- Two-stage risk control applies LTT/CRC to ranked retrieval, choosing parameters that jointly satisfy risk constraints of both stages (retrieve then rerank) — [arXiv 2404.17769](https://arxiv.org/html/2404.17769v3)
- Pareto Testing: efficient control of multiple risks (e.g. FDR and recall-type constraint at once) by ordering candidate thresholds and testing along the Pareto front — [arXiv 2210.07913](https://arxiv.org/pdf/2210.07913)
- Conformal selection: conformal p-values + Benjamini-Hochberg to shortlist candidates with FDR control — described in [arXiv 2604.11305 (post-hoc conformal selection with e-variables)](https://arxiv.org/pdf/2604.11305) [UNVERIFIED: snippet only]
- Temperature scaling = single-parameter Platt scaling, often the most effective post-hoc calibration, does not change argmax/accuracy, evaluated with ECE — [Guo et al. 2017, arXiv 1706.04599](https://arxiv.org/abs/1706.04599v1)
- Set-Encoder: cross-encoder with permutation-invariant inter-passage attention; more effective than pointwise when inter-document aspects (novelty) matter, but passage interaction does not necessarily help plain relevance ranking — [arXiv 2404.06912](https://arxiv.org/pdf/2404.06912)
- Listwise output is a permutation with no thresholdable score; SCaLR adds list-view relevance scores to restore a scale; one calibration paper finds a calibrated pointwise ranker is not significantly worse than setwise — [SCaLR arXiv 2411.04602](https://arxiv.org/html/2411.04602v1); vendor blog claim on cost is [UNVERIFIED/vendor](https://www.zeroentropy.dev/concepts/listwise-reranking/)
- Abstention survey: methods to encourage abstention typically rely on calibration; abstention seen from query, model and human-value views — [Wen et al., TACL 2025, arXiv 2407.18418](https://arxiv.org/abs/2407.18418)

### Inferences
- Practical recipe supported by the above: score all N pairs, take S(q)=max_i s_i, calibrate/threshold S(q) on held-out clear questions (a CRC/LTT risk = question-level false-alarm rate, or FDR over flagged candidates), with a recall constraint via Pareto Testing. This is the direct fix for the 1-(1-p)^N growth; per-pair thresholds alone cannot hold the question-level rate fixed across DBs with different N.
- Per-database N dependence suggests either a per-DB threshold tied to N (Bonferroni/Sidak-like, 1-(1-alpha)^(1/N)) or a conformal threshold calibrated on max-scores per DB size bucket. [my inference, no source]
- A Set-Encoder-style model that sees all candidate descriptions of a DB lets a clear question be "explained away" by a better-matching candidate; evidence it reduces false alarms is absent in the literature found.

### Gaps
- No paper on conformal/LTT specifically for any-of-N candidate detection; no selective-classification-for-cross-encoder paper with numbers found.
- Did not open full text of LTT/CRC papers; guarantees stated from snippets.

## 2. Hard negative mining for cross-encoders / NLI models

### Takeaway
Mined hard negatives are the main lever for pairwise precision but carry false-negative (unlabeled-positive) risk. Documented fixes: cross-encoder denoising (RocketQA), ambiguity-aware sampling (SimANS), and relabeling (RLHN). Direct measurements of a recall cost from hard negatives were not found.

### Cited Findings
- ANCE: in-batch negatives give diminishing gradient norms and slow convergence; selects hard negatives globally from an asynchronously refreshed ANN index — [Xiong et al., arXiv 2007.00808](https://arxiv.org/abs/2007.00808v2)
- RocketQA: sampling top-ranked retrieved passages as negatives introduces false negatives; reports ~70% of non-labeled passages in MS-MARCO sample were actually positives (per search summary); denoising with a cross-encoder that keeps only confidently negative candidates; more filtered at lower ranks — [arXiv 2010.08191](https://arxiv.org/abs/2010.08191), [NAACL 2021](https://aclanthology.org/2021.naacl-main.466)
- Cross-encoder relabeling is far costlier than mining (per Condenser paper) — [arXiv 2104.08253](https://arxiv.org/pdf/2104.08253)
- False negatives also hurt cross-encoders: up to ~56% of MS MARCO training pairs may contain false negatives; removing vs relabeling (RLHN) compared, relabeling gives highest BEIR nDCG@10, gains also for rerankers (e.g. Qwen2.5-3B) — [arXiv 2505.16967](https://arxiv.org/abs/2505.16967)
- SimANS samples "ambiguous" (not hardest) negatives, less likely false negatives — described in survey [arXiv 2211.14876](https://arxiv.org/pdf/2211.14876); negative sampling survey [arXiv 2603.18005](https://arxiv.org/pdf/2603.18005)
- Hard negatives are likelier to be unlabeled positives because they rank highly — [survey arXiv 2211.14876](https://arxiv.org/pdf/2211.14876)

### Inferences
- In this task the "false negative" analogue is a clear-looking question that actually does leave the decision open (label noise from the LLM judge). Denoise by agreement of an independent judge/cross-encoder before using as hard negative.
- Mixing hard negatives with some easy/in-batch ones, and keeping recall-targeted validation, is the standard hedge; I found no quantified recall penalty (gap).

### Gaps
- No source quantifying recall loss from hard-negative training of a cross-encoder classifier; no NLI-specific hard negative study retrieved.

## 3. Related tasks and best small-model results

### Takeaway
Same structure appears in schema linking (RESDSQL/CodeS cross-encoder item classifier), entity linking with NIL, unanswerable-question detection and text-to-SQL triage. Their conventions: threshold on the max candidate score or a NIL/abstain class. Reported numbers for ambiguity detection with small models are weak or sparse.

### Cited Findings
- RESDSQL: cross-encoder scores tables and columns jointly, top-ranked items passed on; separate classifiers for SQL and NatSQL labels — [arXiv 2302.05965](https://arxiv.org/pdf/2302.05965), [repo](https://github.com/zhuboer/resdsql). Schema-classifier recall figures not retrieved.
- CodeS schema filter: RESDSQL-style cross-encoder, 3B bilingual, trained on Spider/BIRD/CSpider, used to shrink schema context — [repo](https://github.com/RUCKBReasoning/text2sql-schema-filter), [arXiv 2402.16347](https://arxiv.org/pdf/2402.16347)
- Entity linking NIL: threshold on all-candidate scores is the common baseline (mention NIL if all scores below threshold); threshold + deep models still SOTA per BLINKout; NEL dataset shows training NIL mention types strongly affect NIL accuracy — [BLINKout arXiv 2302.07189](https://arxiv.org/pdf/2302.07189), [Learn to Not Link arXiv 2305.15725](https://ar5iv.labs.arxiv.org/html/2305.15725)
- Event linking: instead of arbitrary threshold, cross-encoder trained to predict NIL on synthetic negative queries — [arXiv 2403.15097](https://arxiv.org/pdf/2403.15097)
- SQuAD 2.0: strong model drops from 86% F1 (v1.1) to 66% (v2.0); humans 89.5; >50k adversarial unanswerable questions; evaluation reports HasAns/NoAns and best-F1 over no-answer threshold — [arXiv 1806.03822](https://arxiv.org/abs/1806.03822)
- TriageSQL: 5-class (small talk, answerable, ambiguous, lack data, unanswerable by SQL); RoBERTa baseline overall F1 0.66 [UNVERIFIED, README only] — [arXiv 2010.12634](https://arxiv.org/abs/2010.12634), [README](https://github.com/yszh8/TriageSQL)
- TrustSQL: TriageSQL-type work covers question typing/column linking but not SQL-generation reliability — [arXiv 2403.15879](https://arxiv.org/pdf/2403.15879v2)
- PRACTIQ: conversational dataset, 4 ambiguous + 4 unanswerable categories — [arXiv 2410.11076](https://arxiv.org/pdf/2410.11076v1)
- AMBROSIA (NeurIPS 2024 D&B): scope/attachment/vagueness, 846 multi-table DBs; best model Llama3-70B only 31% recall on ambiguous vs 66% on unambiguous [per search summary] — [arXiv 2406.19073](https://arxiv.org/abs/2406.19073)
- AmbiQT: >3,000 examples with two plausible SQL readings — [arXiv 2310.13659](https://ar5iv.labs.arxiv.org/html/2310.13659)
- AmbiSQL: 87.2% precision of ambiguity detection (own dataset) [UNVERIFIED, snippet] — [arXiv 2508.15276](https://arxiv.org/html/2508.15276v2)
- CLARITY (Apr 2026): LLMs flag ambiguity but often fail to localize responsible schema elements; drops with multiple ambiguity types — [arXiv 2604.22313](https://arxiv.org/html/2604.22313) [UNVERIFIED]
- "Two Surfaces of Ambiguity" (VLDB AIDB 2026): introspection vs sampling-disagreement detection, complementary, on BIRD-Interact with open-weight LLMs — [PDF](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf) [UNVERIFIED]
- CLAMBER (ACL 2024): ~12K examples, taxonomy; CoT/few-shot prompting gives marginal gains and overconfidence — [arXiv 2405.12063](https://arxiv.org/abs/2405.12063)
- AmbiEnt (EMNLP 2023): 1,645 linguist-annotated examples; GPT-4 disambiguations judged correct 32% vs 90% for dataset; multilabel NLI model flags ambiguity-driven misleading claims — [arXiv 2304.14399](https://arxiv.org/abs/2304.14399)

### Inferences
- Multi-label NLI-style (entail/neutral/contradict set) as in AmbiEnt is the closest published small-model recipe to "does this pair leave the reading open".
- NIL-style "abstain if max score < tau" is exactly this task's decision rule; EL results suggest synthetic hard negative queries for the abstain class beat a bare threshold (single source, event linking).

### Gaps
- No small-encoder ambiguity detector with false-alarm-per-clear-question numbers found. No NLI zero-shot many-label or claim-evidence relevance numbers retrieved.

## 4. Span/token tagging vs pair classification

### Takeaway
Little direct evidence. Span-level ambiguity work is emerging (ShaQ), but no study showing tagging yields lower false-alarm rates than pair classification.

### Cited Findings
- ShaQ (May 2026): span-level localization of input ambiguity via Shapley values over conditional-entropy drop; claims SOTA ambiguity detection on AmbigQA and AmbiEnt — [arXiv 2605.28170](https://arxiv.org/html/2605.28170) [UNVERIFIED]
- SpanUQ (Jul 2026, generation uncertainty, not question ambiguity): BIO tagger worst because spans overlap — [arXiv 2607.05721](https://arxiv.org/pdf/2607.05721) [UNVERIFIED]
- CLAM: question-level ambiguity via log-prob of "True" token — [arXiv 2212.07769](https://arxiv.org/pdf/2212.07769)
- Ambiguity taxonomy with 11 types (lexical, syntactic, coreferential...) — [arXiv 2403.14072](https://arxiv.org/html/2403.14072v1)

### Inferences
- A cue-span requirement could act as a second gate (flag only if both pair score high and a cue span aligns with the candidate's trigger words); plausible false-alarm reduction but unsupported by data found.

### Gaps
- No labeled ambiguous-span dataset for questions found; no comparison tagging vs pair classification.

## 5. Distilling an LLM judge into a small encoder

### Takeaway
Standard recipe: LLM labels a large unlabeled pool, soft labels (probabilities or vote fractions) plus hard-label CE with KL at temperature T. Reported student-vs-teacher gaps are task specific and mostly non-peer-reviewed.

### Cited Findings
- 200,000 texts annotated by an LLM (Mistral Large 3) to train lightweight encoder classifiers — [arXiv 2603.29497](https://arxiv.org/pdf/2603.29497)
- Soft-label distillation of LLM class probabilities into smaller student for scoring — [arXiv 2312.15842](https://arxiv.org/abs/2312.15842v3)
- RED-CT: soft labels from LLM predictions for edge classifier training — [arXiv 2408.08217](https://arxiv.org/pdf/2408.08217.pdf)
- Encoder trained with Hinton-style distillation on LLM scores as soft targets — [arXiv 2412.09807](https://arxiv.org/pdf/2412.09807)
- Blog: 4B student 95.2% vs teacher 93.9% using 3-vote ratio as soft labels [UNVERIFIED, blog] — [link](https://dev.classmethod.jp/en/articles/reona-dgx-spark-switchyard-distill-classifier/)

### Inferences
- Using vote fractions from multiple judge runs as soft labels also gives a way to down-weight or drop disputed examples (judge-noise filter) before they become hard negatives.

### Gaps
- No recipe quantifying label volume vs student gap for ambiguity-type judgments; no synthetic-data quality filter study retrieved.

## 6. Evaluation conventions and prevalence

### Takeaway
Under low prevalence report precision/false-alarm rate at fixed recall and AUPRC alongside AUROC; AUROC can hide a large false alarm count. No credible estimate of real-world ambiguity prevalence in text-to-SQL logs was found.

### Cited Findings
- Saito and Rehmsmeier: PR plots more informative than ROC for imbalanced data — [PLOS ONE 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4349800); counterview that ROC accurately assesses imbalanced data — [Patterns 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11240176/)
- SQuAD 2.0 eval convention: separate HasAns/NoAns plus best-F1 over no-answer threshold — [arXiv 1806.03822](https://arxiv.org/abs/1806.03822), [HF metric](https://huggingface.co/spaces/evaluate-metric/squad_v2/blob/main/README.md)
- AMBROSIA reports recall on ambiguous vs unambiguous separately — [arXiv 2406.19073](https://arxiv.org/abs/2406.19073)

### Inferences
- Recommended report: false alarms per 100 clear questions (question-level, over all N candidates) at recall 0.8/0.9, with bootstrap CI, per-N breakdown; plus AUPRC at a stated prevalence (reweight precision to target prevalence since benchmark prevalence is inflated).

### Gaps
- No prevalence estimate for ambiguity in text-to-SQL or search logs found (benchmarks are constructed, not natural). Not searched: query-log clarification-need rates in web search.
