# Experiments and baselines in ambiguity / clarification / abstention papers for text-to-SQL (as of late 2026)

Scope note: facts below were read from the fetched page (arXiv HTML/abs, ACL, NeurIPS). Several PDFs (AMBROSIA PDF, Sphinteract PDF, ARCS, Probing Ambiguity, Two Surfaces of Ambiguity) came back as compressed binary, so only their metadata is verified; their results are UNVERIFIED. No OpenReview reviews were found, so "what reviewers ask for" is INFERRED from what the papers themselves run. Note: arXiv IDs 2610.xxxxx are Oct 2026 preprints with no venue listed.

## 1. AMBROSIA / AmbiQT and follow-ups: tasks, metrics, baselines, zero-/few-shot numbers, splits

### Takeaway
The standard task in both benchmarks is NOT binary detection. It is "produce one SQL per interpretation", scored by recall / precision / AllFound (AMBROSIA) or top-k coverage (AmbiQT); coverage, recall and full-coverage are the headline metrics. Binary detection accuracy appears only as a side analysis (AMBROSIA zero-shot Llama3-70B) and in CLARITY / AmbiSQL. Binary detection on AMBROSIA/AmbiQT alone is therefore a non-standard evaluation and reviewers will want the standard interpretation-coverage metric or a clear justification.

### Cited Findings
- AMBROSIA: Saparina and Lapata, NeurIPS 2024 Datasets and Benchmarks. Ambiguity types: scope, attachment, vagueness; 16 domains, 846 multi-table databases, 4,242 SQL queries in total. — [NeurIPS page](https://nips.cc/virtual/2024/poster/97762); [arXiv 2406.19073](https://arxiv.org/abs/2406.19073)
- AMBROSIA metrics: Recall (primary), precision, AllFound (share of ambiguous questions with recall 100%). Models (zero-shot): OpenChat-7B, Llama3-8B, Llama3-70B, CodeLlama-70B, GPT-3.5 Turbo, GPT-4o; few-shot uses Llama3-70B and GPT-4o. Two prompt styles: "Prompt" (ask for SQL for every interpretation; temp 0.5, 5 seeds except OpenAI) and "Beam" (beam size 5, top 5). — [AMBROSIA HTML](https://arxiv.org/html/2406.19073)
- AMBROSIA zero-shot (ambiguous recall / unambiguous recall / AllFound): Llama3-70B 30.7 / 64.5 / 1.9; GPT-4o 27.1 / 63.4 / 0.4 (GPT-4o precision 51.1 on ambiguous). AllFound stays <= ~2% for all models. Per type, Llama3-70B ambiguous recall: scope 41.5, attachment 12.7, vagueness 35.6. — [AMBROSIA HTML](https://arxiv.org/html/2406.19073)
- AMBROSIA few-shot: Llama3-70B 1-shot recall 32.4, AllFound 3.7; with definitions of all three types 35.0 / 3.0; GPT-4o 1-shot 31.3 / 4.5. Gains not statistically significant given 2-7% std over seeds. — [AMBROSIA HTML](https://arxiv.org/html/2406.19073)
- AMBROSIA split: 10% of data reserved for few-shot examples; authors recommend evaluating on the rest. No fixed train/test split in the original paper (no fine-tuning there). The follow-up re-splits it (Ambrosia*) for training. — [AMBROSIA HTML](https://arxiv.org/html/2406.19073); [Disambiguate First](https://arxiv.org/html/2502.18448v2)
- AMBROSIA detection side-result: zero-shot Llama3-70B asked "is the question ambiguous?" labelled 81.2% of ambiguous questions correctly but only 26.1% of unambiguous ones (over-flags). This is the closest published number to binary detection; it exposes the false-alarm problem. — [AMBROSIA HTML](https://arxiv.org/html/2406.19073)
- AMBROSIA annotation quality: no inter-annotator agreement statistic reported; authors manually reviewed all submissions and validated databases and annotations. — [AMBROSIA HTML](https://arxiv.org/html/2406.19073)
- AmbiQT: Bhaskar, Tomar, Sathe, Sarawagi, "Benchmarking and Improving Text-to-SQL Generation under Ambiguity", EMNLP 2023 (Main). >3000 examples, each with two plausible SQLs (lexical and/or structural ambiguity: column, table, join, precomputed aggregate). Metric: coverage of all valid interpretations in top-k; top-5 EM/EX on Spider and Kaggle DBQA. Baselines: beam search variants, LLM systems, LogicalBeam (up to 2.5x better at generating all candidate SQLs). — [arXiv 2310.13659](https://arxiv.org/abs/2310.13659); [ACL Anthology](https://aclanthology.org/2023.emnlp-main.436)
- Disambiguate First, Parse Later: Saparina and Lapata, arXiv 2502.18448 (Feb 2025; venue not verified on the page I read, UNVERIFIED). Filters AmbiQT test (~3K) to 1.8K non-empty-result examples; adds synthetic reference interpretations. Metrics: Full Interpretation Coverage, Single Interpretation Coverage, Recall, Precision (by execution result). Baselines: 0-shot, 3-shot, SFT end-to-end; interpretation prompting, prompting + self-correction, fine-tuning on gold interpretations. Models: Llama-3.1 8B generator (Qwen-2.5 7B, Gemma-2 9B alternatives), Qwen2.5-Coder 32B parser, LoRA infilling; Llama 3.1 70B comparison. — [HTML v2](https://arxiv.org/html/2502.18448v2)
- Numbers (single / full coverage %): AmbiQT: end-to-end SFT 82.1 / 63.2; interpretation prompting 81.8 / 26.0; proposed 92.3 / 53.2. Ambrosia: SFT 38.0 / 0.4; prompting 81.9 / 16.9; proposed 84.4 / 18.8; gold-interpretation upper bound 49.0 full. Parser 7B vs 32B: AmbiQT full coverage 40.2 vs 53.2. Training on both: 92.5 / 54.0 AmbiQT. — [HTML v2](https://arxiv.org/html/2502.18448v2)
- Same paper: no ambiguity-detection metric and no human evaluation; only a manual error study of 50 failures; on unambiguous Ambrosia questions the method gets 77.9%. — [HTML v2](https://arxiv.org/html/2502.18448v2)
- CLARITY (Sarwar, Moghimifar, Hoang, Ma, Xu, Saleh, Zaremoodi, Sil, Kirchhoff; Oracle), arXiv 2604.22313, Apr 2026; a "2026.acl-industry.86" Anthology PDF appeared in search so ACL 2026 Industry track is likely (UNVERIFIED). Tasks: single-turn (list all interpretations), multi-turn (resolved SQL), ambiguity detection (flag ambiguous schema elements, scored with AmbiSQL). Metrics: Detection Accuracy (DA) and Match Accuracy (MA); EA/SEM/LEM on Spider, EA on BIRD. LLMs zero-shot temp 0: LLaMA-3.3, GPT-4o, GPT-4.1, GPT-5, Grok-3 Mini Fast. — [arXiv HTML](https://arxiv.org/html/2604.22313)
- CLARITY numbers: DA ~98-100% but MA much lower (AmbiSQL uni-facet column on Spider: 99.6 DA, 57.8 MA; multi-facet column MA 20.4 Spider, 5.4 BIRD). Human validation of data: most categories 93.7-100%, BIRD multi-facet value 81.2%. Few-shot GPT-5 multi-facet SEM 5.2 zero-shot -> 60.1 with metadata + uni+multi exemplars. — [arXiv HTML](https://arxiv.org/html/2604.22313)
- AmbiSQL: Ding, Lin, Zeng, Zhu, Ding, Zhou (Alibaba), arXiv 2508.15276 (SIGMOD'26 demo per page). Eval on only 40 ambiguous queries from BIRD and TAG, GPT-4o. Detection P/R/F1 87.2 / 89.1 / 88.2; SQL EM with XiYan-SQL 42.5% -> 92.5% with AmbiSQL (TAG 20 -> 85, BIRD 75 -> 100). No user study. Taxonomy-level P/R/F1 per category reported. — [arXiv v1](https://arxiv.org/html/2508.15276v1)
- Unverified/only metadata: "Probing Ambiguity: Adversarial Intent Resolution for Robust Text-to-SQL" (Yin, Peng, Uddin, Babinsky, Liu, Kumar; arXiv 2610.24248, Oct 2026) reportedly evaluates on AMBROSIA's split and AmbiQT per a search summary, numbers UNVERIFIED — [arXiv](https://arxiv.org/pdf/2610.24248). "ARCS: Towards Precise Text-to-SQL via Structured Disambiguation" (Hu, Feng, Otani, Bhutani; arXiv 2610.09396) — results UNVERIFIED. "Two Surfaces of Ambiguity: Complementary Detection for Text-to-SQL" (Liu, Erdelt; VLDB 2026 AIDB workshop, metadata says ACM format) — results UNVERIFIED — [PDF](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf).

### Inferences
- A paper reporting only binary accuracy/F1 will be asked for (a) the standard coverage/recall-of-interpretations view or an argument why detection is the right task, (b) per-ambiguity-type breakdown (scope/attachment/vagueness on AMBROSIA; C/T/J/P on AmbiQT), (c) recall on unambiguous questions, i.e. false-alarm rate (AMBROSIA's own LLM detection result 26.1% on unambiguous is the reference weakness).
- CLARITY shows detection accuracy hides localization failure (99.6 DA vs 57.8 MA); a "names the right place" metric is now expected.
- Zero-shot LLM reference points to beat/compare: Llama3-70B 81.2% recall on ambiguous vs 26.1% on unambiguous (AMBROSIA); CLAMBER-style GPT-3.5 54% accuracy (see section 5).

### Gaps
- AMBROSIA paper text beyond 100k characters of HTML, and its Limitations section, not read. No standard train/dev/test split for AMBROSIA found beyond the 10% few-shot reserve and Ambrosia* re-split.
- No paper found that reports binary detection F1 for GPT-4-class models on AMBROSIA/AmbiQT with a proper per-type table.

## 2. Downstream experiments: does detection help end-to-end text-to-SQL; how is the user simulated

### Takeaway
Yes, the interactive papers report execution/EM gains from asking, nearly always with a gold-annotation-driven simulated user; coverage of interpretations is the metric when the system returns all readings instead of asking.

### Cited Findings
- Sphinteract (Zhao et al., PVLDB vol 18 no 4, pp 1145-1158, 2024/2025, "Sphinteract: Resolving Ambiguities in NL2SQL Through User Interaction"): Summarize-Review-Ask loop; reports EX gains of +42.3% on KaggleDBQA and +26.86% on BIRD zero-shot (from a search snippet; full PDF unreadable, UNVERIFIED) — [VLDB](https://vldb.org/pvldb/volumes/18/paper/Sphinteract%3A%20Resolving%20Ambiguities%20in%20NL2SQL%20Through%20User%20Interaction)
- Qiu, Li, Su, Chen, "Interactive Text-to-SQL via Expected Information Gain for Disambiguation", arXiv 2507.06467 (Jul 2025, no venue confirmed). Datasets: ambiguous Spider subset (290 examples, top-candidate confidence <0.7), AmbiQT, Spider 2.0. User simulated from AmbiQT gold disambiguation annotations. Spider subset EX: Random 70.1, Max Prob 72.1, Info Gain 73.4, EIG 76.6; single- to multi-turn Spider EX 75.1 -> 76.6, AmbiQT EX 63.92 -> 65.26. Spider 2.0 EX with EIG: DIN-SQL 1.46 -> 4.41, DAIL-SQL 5.68 -> 8.56, Spider-Agent 13.71 -> 17.12, LinkAlign 24.86 -> 27.91. Interaction cost (number of questions, latency) NOT reported; text and tables inconsistent. — [arXiv](https://arxiv.org/html/2507.06467)
- AmbiSQL: EM 42.5 -> 92.5 on 40 queries (see above). — [arXiv v1](https://arxiv.org/html/2508.15276v1)
- BIRD-Interact: Huo et al., ICLR 2026 (Oral), arXiv 2510.05318. 600 tasks (Full) / 300 (Lite); function-driven user simulator per database; c-Interact (fixed protocol) and a-Interact (agentic); GPT-5 completes 8.67% (c) and 17.00% (a). Metric: task completion via executable test cases. — [arXiv](https://arxiv.org/abs/2510.05318)
- PRACTIQ: Dong et al., NAACL 2025 (long.13, pp 255-273), 2,800 conversations; subtask 2 clarification SQL prediction with DIN-SQL: Claude 3.5 Sonnet 79.21% on answerable, ~72% ambiguous/unanswerable; Llama-3.1 70B 76.31% / 67.58%. — [arXiv HTML](https://arxiv.org/html/2410.11076v1); [ACL](https://aclanthology.org/2025.naacl-long.13)
- "Beyond Correctness: Resolving Underspecification in Agentic Text-to-SQL" (Li, Gong, Kanellis, Narayanaswamy; arXiv 2610.02739, Oct 2026): argues correct execution does not prove ambiguity resolved (agent may guess right); proposes PlanPool; measures ambiguity coverage and "silent failures" on three benchmarks derived from BIRD-Interact and Spider. Details of setup UNVERIFIED (abstract only). — [arXiv](https://arxiv.org/abs/2610.02739)
- CLARITY simulates users with LLM-generated multi-turn dialogues with four response types (concise helpful, verbose helpful, partially helpful, unhelpful); verbose gives higher EA. — [arXiv HTML](https://arxiv.org/html/2604.22313)

### Inferences
- A detection-only paper is expected to include at least one downstream plug-in test: detector flags -> gold-clarification (simulated from annotated interpretation) -> EX of a fixed parser, versus always-parse and always-ask. Also report "ask rate" and cost of unnecessary questions.
- Beyond Correctness argues EX alone is insufficient; reviewers may want ambiguity coverage / silent-failure metrics.

### Gaps
- Sphinteract experiment details (user simulation, number of questions) unread. Qiu et al. is not shown to be peer-reviewed.

## 3. Efficiency and no-LLM-at-inference arguments

### Takeaway
Few ambiguity papers report latency/cost; the efficiency argument comes from adjacent text-to-SQL work (schema linking, routing). A no-LLM detector should report latency, throughput, tokens/cost per question itself, since the literature supplies little to cite.

### Cited Findings
- LitE-SQL (arXiv 2510.09014; authors not recorded, UNVERIFIED): replaces LLM schema linking with a retriever over pre-computed schema embeddings (only the question encoded at inference); claims comparable/superior accuracy with 2x-30x fewer parameters than LLM-based methods. — [arXiv](https://arxiv.org/pdf/2510.09014v1) (snippet only)
- Malekpour et al., "Towards Optimizing SQL Generation via LLM Routing", arXiv 2411.04319: router picks cheapest adequate LLM; only dollar cost analysed, latency omitted. — [arXiv](https://arxiv.org/abs/2411.04319) (snippet only)
- Qiu et al. claim fewer interactions and O(N) vs O(NM) complexity but report no counts, latency or LLM cost. — [arXiv](https://arxiv.org/html/2507.06467)
- TrustSQL uses pipeline abstention: a fine-tuned 7B detector (SQLCoder-7b-2, CLSM trained on TriageSQL) vs GPT-4o prompted detector (CLSP), and unified confidence methods (MaxEnt, MaxProb, Mahalanobis), i.e. the small-model-vs-LLM comparison is an accepted baseline family. — [TrustSQL v6](https://arxiv.org/html/2403.15879v6)

### Inferences
- Expected: table of per-question latency (CPU/GPU), tokens, dollar cost vs GPT-class zero-shot and per-question few-shot; amortised offline cost per database (LLM calls to build the places) must be reported, since reviewers will ask about it.

### Gaps
- No ambiguity-detection paper found with a latency/cost table. LitE-SQL and routing papers only seen via search snippets.

## 4. Robustness, generalisation, false alarms, human evaluation

### Takeaway
Cross-benchmark transfer (train/design on one, test on the other), per-type breakdown, and recall on unambiguous questions are the common robustness checks; human validation of data is common, formal inter-annotator agreement is rare except PRACTIQ and CLAMBER.

### Cited Findings
- Disambiguate First trains on one dataset and tests on the other, plus training on both and Ambrosia* re-split (e.g. 88.0 / 30.0 on AmbiQT when trained Ambrosia-style). Generalisation across annotation styles, schema structures and ambiguity types is its claimed contribution. — [HTML v2](https://arxiv.org/html/2502.18448v2)
- False alarm: AMBROSIA includes unambiguous counterparts of ambiguous questions; Llama3-70B only 26.1% correct on them (over-flags). — [AMBROSIA HTML](https://arxiv.org/html/2406.19073)
- DTE ("Know What I Don't Know: Handling Ambiguous and Unanswerable Questions for Text-to-SQL", Wang, Gao, Li, Lou; Beihang/MSRA; arXiv 2212.08902; venue not shown on page, UNVERIFIED) shows it does not harm normal questions (WTQ EX 54.2 vs 53.8 ETA) and reports on a realistic set (75.2% ambiguous, 70.2% unanswerable labeling accuracy); an analysis of ~3,000 failed questions. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.08902)
- PRACTIQ human eval: 9-way category accuracy of labels 88.33%, binary 93.75%; conversation quality 90 convs x 2 annotators, Krippendorff alpha 0.82 (naturalness), 0.68 (factuality), 0.76 (helpfulness). — [arXiv HTML](https://arxiv.org/html/2410.11076v1)
- CLARITY human validation 93.7-100% per category. — [arXiv HTML](https://arxiv.org/html/2604.22313)
- Qiu et al. use Spider 2.0 as generalisation test. — [arXiv](https://arxiv.org/html/2507.06467)
- CLAMBER human eval of 400 generated questions, 3 annotators, Krippendorff alpha >0.70. — [arXiv HTML](https://arxiv.org/html/2405.12063v2)

### Inferences
- Expected additions: false-alarm rate on Spider dev / BIRD dev (not found reported by any paper I opened, so it would be a novel and reviewer-pleasing check; do not claim it is standard); unseen-database split by database not by question; human review of a sample of flagged "places"/explanations with agreement (kappa/alpha); real-user questions (BEAVER, Spider 2.0) as stress test.

### Gaps
- BEAVER, enterprise logs: no ambiguity paper found. Spider-dev/BIRD-dev false-alarm numbers: none found.

## 5. Stronger baselines reviewers ask for

### Takeaway
Papers use: zero/few-shot LLM prompts (0-3 shots, with/without CoT), fine-tuned small LLM (LoRA 8B), fine-tuned BERT-style tagger, confidence/entropy and sampling-agreement abstention. A plain fine-tuned encoder classifier is the baseline family closest to the new model; DTE used BERT and BERT-large; TrustSQL used fine-tuned 7B detector.

### Cited Findings
- Fine-tuned small LLM: Disambiguate First uses LoRA/SFT on Llama-3.1 8B (see numbers above); end-to-end SFT beats prompting on AmbiQT single coverage. — [HTML v2](https://arxiv.org/html/2502.18448v2)
- Fine-tuned encoder: DTE vs ETA+BERT/BERT-large vs heuristic n-gram on NoisySP test, AMB-span labeling accuracy: heuristic 57.8, ETA+BERT 75.6, ETA+BERT-large 76.4, DTE+BERT 81.4, DTE+BERT-large 83.2; AMB grounding 82.4 vs 62.4. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.08902)
- Few-shot / CoT: PRACTIQ 0-3 shots per category, 9-way classification: Claude 3.5 Sonnet 77.4% (oracle cell values) / 74.3% without; most others <60%; Llama-3.1 70B <20% with >=2 shots (degenerate output). No fine-tuning (time constraint). — [arXiv HTML](https://arxiv.org/html/2410.11076v1)
- CLAMBER: 4 prompt schemes (zero/few-shot x CoT/no CoT; 2 random shots, 3 prompts averaged). ChatGPT best: accuracy 54.25, F1 52.77; Llama2-70B zero-shot acc 50.37, F1 34.27 (predicts ambiguous too often); CoT raised ECE (Llama2-13B 28.48 -> 45.14) i.e. overconfidence; calibration reported with ECE and AUROC. Paper has no fine-tuned baseline. — [CLAMBER HTML](https://arxiv.org/html/2405.12063v2); ACL 2024 long.578 [ACL](https://aclanthology.org/2024.acl-long.578)
- Confidence/sampling abstention: TrustSQL MaxEnt/MaxProb, Mahalanobis, and SQLPrompt[Voting] (abstain unless 5 samples agree); penalty-based reliability score RS(0), RS(10), RS(N); Abstain-All scores 50. Example: T5[MaxEnt] RS(0) 74.6 Advising / 85.3 EHRSQL; RS(10) 28.6 / 36.1. — [TrustSQL v6](https://arxiv.org/html/2403.15879v6); TrustSQL by Lee, Chay, Cho, Choi (KAIST) [arXiv](https://arxiv.org/html/2403.15879v4)
- Self-consistency with execution comparison appears here only as TrustSQL's voting abstention and in Qiu et al.'s confidence-filtered subset; no paper found using execution-result disagreement as the primary ambiguity detector with reported detection F1 (UNVERIFIED absence).
- Retrieval-augmented few-shot: not found as a baseline in any opened ambiguity paper. AMBROSIA uses random shots (1-3) only.

### Inferences
Priority baselines: (1) plain DeBERTa-v3-base on question+schema (no places) fine-tuned on the same data; (2) LoRA 7-8B fine-tuned classifier; (3) GPT-class per-question few-shot + CoT (with calibration metrics); (4) execution-disagreement of sampled SQL; (5) the AmbiSQL system as a named published detector (it has a public taxonomy and P/R/F1 protocol). Report n-shot sensitivity since AMBROSIA found few-shot gains within noise.

### Gaps
- No typical fine-tuned-encoder result on AMBROSIA/AmbiQT found. Retrieval-augmented few-shot baseline results not found.

## 6. Explanation quality

### Takeaway
Three styles: span/element localisation (DTE grounding accuracy; CLARITY Match Accuracy against annotated schema targets), category classification (PRACTIQ 9-way; AmbiSQL per-category P/R/F1), interpretation coverage (AMBROSIA/AmbiQT).

### Cited Findings
- DTE: sequence-labeling and grounding accuracy per label (COL, VAL, AMB, UNK, O); error analysis: wrong detection 25%, widened span 30%, narrowed span 25%, other grounding 20%; explanation candidates checked by 3 annotators (~5% low quality). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.08902)
- CLARITY: MA much lower than DA (see section 1). — [arXiv HTML](https://arxiv.org/html/2604.22313)
- AmbiSQL: per-category detection and classification P/R/F1 over 8 sub-categories (e.g. unclear schema reference 84.2 / 88.9 / 86.5). — [arXiv v1](https://arxiv.org/html/2508.15276v1)
- PRACTIQ: category classification 9-way and human rating of clarification helpfulness (alpha 0.76). — [arXiv HTML](https://arxiv.org/html/2410.11076v1)
- Disambiguate First: manual error study on 50 samples (redundant/over-general interpretations, intent-missing, SQL errors ~17-33% each). — [HTML v2](https://arxiv.org/html/2502.18448v2)

### Gaps
- No paper found with a metric for explanation text quality itself beyond human helpfulness ratings.

## 7. Typical ablations and statistical tests

### Cited Findings
- Ablations seen: component removal (DTE sequence-labeling module; infilling in Disambiguate First), selection strategy (Qiu et al.), parser size 7B vs 32B, generator choice, single vs multi-turn, few-shot count and definitions, training-set choice, prompt metadata and exemplar type (CLARITY). — sources as above.
- Statistics: multi-seed means with std (AMBROSIA: 5 seeds, std 2-7%, authors state few-shot gains not significant). Formal significance tests (bootstrap, McNemar) were not seen in any opened paper (UNVERIFIED absence). TrustSQL varies the penalty parameter rather than testing significance.

### Inferences
- Multiple seeds with std, bootstrap CIs and a paired test for detector comparisons would exceed the field norm and pre-empt reviewer comments; ablate offline places (with/without LLM-listed places, schema rules only vs LLM only), per ambiguity class (element/operation/extent), and the decision rule.

### Gaps
- No OpenReview review text was found for any of these papers; items on reviewer expectations are inferred, not sourced.

## Prioritised experiment list (derived)
1. Per-question few-shot + CoT strong LLM baseline and plain fine-tuned DeBERTa (no places) baseline, same training data. (DTE, CLAMBER, PRACTIQ, TrustSQL precedents)
2. False-alarm/unambiguous recall: AMBROSIA unambiguous counterparts, Spider dev, BIRD dev. (AMBROSIA 26.1% result)
3. Per-type breakdown and localisation/explanation metric (CLARITY MA, DTE grounding, AmbiSQL category P/R/F1).
4. Cross-benchmark and unseen-database transfer (Disambiguate First protocol; Qiu et al. Spider 2.0).
5. Downstream: detector -> simulated gold clarification or all-interpretations -> EX / coverage (Qiu et al., Sphinteract, AmbiSQL, BIRD-Interact).
6. Efficiency table: latency, cost, amortised offline cost.
7. Human review of flagged places with agreement statistic (PRACTIQ, CLAMBER protocol).
8. Seeds, CIs, significance tests, ablations of offline places and decision rule.
