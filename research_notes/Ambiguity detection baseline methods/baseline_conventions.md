# Baseline conventions in ambiguity evaluation for text-to-SQL (state as of 2026-12-11)

Method note (read first).
- Pages were opened through a summarising fetch tool, so numbers below are as extracted by that tool from the arXiv HTML, not checked against raw PDF text. The only paper read as raw text by me is "Two Surfaces of Ambiguity" (VLDB 2026 AIDB workshop PDF).
- Most arXiv HTML pages are longer than the 100k characters read; appendices past that point are unread. This is flagged per paper.
- "OPENED" = main text read this session. "PRIOR NOTES" = taken from the earlier notes in `research_notes/Text to SQL ambiguity literature/` and not re-opened. "UNVERIFIED" = seen only in a search snippet or reference list.
- Not done: Google Scholar / Semantic Scholar "cited by" crawls, Papers with Code, OpenReview reviews. Citing papers were found by topic search only, so the lists are a lower bound.

Terms used throughout (plain meaning):
- Recall / Precision (AMBROSIA style): each question has a gold set of SQL queries, one per reading. Recall = share of gold readings whose execution result is matched by some predicted SQL; precision = share of predicted SQLs that match some gold reading.
- AllFound = Full coverage = BothInTopK: share of ambiguous questions for which every gold reading was produced. Single coverage = One-Found = EitherInTopK: at least one gold reading produced.
- Binary detection: one ambiguous / clear decision per question. False alarm: a clear question flagged as ambiguous.
- EX / EA: execution accuracy of the final SQL. NR: BIRD-Interact normalized reward (0.7 x phase-1 success + 0.3 x phase-2 success).

## Q1. Per benchmark: which papers report on it, their baselines, best number

### Takeaway
AMBROSIA is the only benchmark with a real comparison chain (AMBROSIA -> Disambiguate First -> IntentRL -> AIR), and its de facto protocol is the 2025 re-split with 131 ambiguous + 309 unambiguous test questions, scored by recall / precision / full coverage; the published best is IntentRL (Qwen3-4B, RL-trained) at 82.4 recall / 77.5 precision / 74.1 full coverage on ambiguous questions. Every other benchmark (AmbiQT aside, as a secondary out-of-domain test) is evaluated essentially only by its own authors with rows of zero-shot LLMs, so there is no inherited baseline set there.

### Cited Findings

Evidence table. Rows are papers; "best" is the best number in that paper for that benchmark.

| Benchmark | Paper (status) | Baselines in its main table | Split, metric | Best number in the paper |
|---|---|---|---|---|
| AMBROSIA | Saparina & Lapata, AMBROSIA, NeurIPS 2024 D&B (OPENED, PRIOR NOTES for main table) | Zero-shot "Prompt" (ask for one SQL per reading) and "Beam" (top-5 beam) on OpenChat-7B, Llama3-8B/70B, CodeLlama-70B, GPT-3.5, GPT-4o; 1-3 shot | All data minus 10% few-shot reserve; recall, precision, AllFound | Llama3-70B Prompt: recall 30.7, precision 42.7, AllFound 1.9; GPT-4o 1-shot AllFound 4.5 |
| AMBROSIA + AmbiQT | Saparina & Lapata, "Disambiguate First, Parse Later" (arXiv 2502.18448v2; ACL Findings 2025 per a later paper's reference list, venue UNVERIFIED on primary page) (OPENED) | 0-shot prompt, 3-shot prompt, end-to-end SFT, interpretation prompting, prompting + self-correction, SFT on gold interpretations; Llama-3.1 70B 0/3-shot in Table 7 | AmbiQT test filtered 3K -> ~1.8K; Ambrosia original and Ambrosia* re-split (131 ambiguous test); single / full coverage, recall, precision | Ours: AmbiQT 92.3 / 53.2 / 72.8 / 38.2; Ambrosia 84.4 / 18.8 / 51.9 / 24.2 (Table 1). SFT has higher AmbiQT full coverage (63.2). Ambrosia*: Ours 87.8 / 30.5; plain text-to-SQL fine-tune 77.1 / 66.4 (Table 6) |
| AMBROSIA + AmbiQT | Saparina & Lapata, "Reasoning about Intent for Ambiguous Requests" = IntentRL (arXiv 2511.10453v4, Aug 2026, no venue on page) (OPENED, first 100k chars) | IntentPrompt (Qwen3 4B and 235B, instruct and thinking), SFT 4B, DisambigParse (= Disambiguate First) | AMBROSIA re-split: train 1,026 amb + 2,380 unamb; test 131 amb + 309 unamb. AmbiQT 1,954 examples, out-of-domain only. Recall, precision, full coverage, reported separately for ambiguous and unambiguous | AMBROSIA ambiguous: 82.4 / 77.5 / 74.1; unambiguous recall 88.7, precision 74.7 (Table 3). vs DisambigParse 59.7 / 26.3 / 30.5 (Table 5). AmbiQT OOD: 66.9 / 58.2 / 49.1 (Table 6) |
| AMBROSIA + AmbiQT | Yin et al., "Probing Ambiguity: Adversarial Intent Resolution" = AIR (arXiv 2610.24248v1, Oct 2026, no venue) (OPENED) | "Prompt Baseline" (Claude Sonnet 4.5) and IntentRL only | AMBROSIA 440 test (131 amb + 309 unamb), pooled; AmbiQT preprocessed validation, 1,911; recall, precision, F1, One-Found, All-Found; two contexts (full DB vs schema only) | AMBROSIA full DB: IntentRL F1 0.786 / All-Found 0.823 beats AIR 0.729 / 0.758. Schema only: AIR 0.679 / 0.701 beats IntentRL 0.618 / 0.664 (Table 1). AmbiQT full DB F1: AIR 0.686 vs IntentRL 0.594; All-Found IntentRL 0.525 vs AIR 0.439 (Table 4) |
| AMBROSIA (transfer) + BIRD-Interact-Lite | Liu & Erdelt, "Two Surfaces of Ambiguity", VLDB 2026 AIDB workshop (OPENED, raw text) | AMBROSIA: Llama3-70B Prompt and Beam quoted from the AMBROSIA paper, plus same-model plain baseline. BIRD-Interact: unmodified ReAct runner. Own probes: single-call introspection (Si-1), sampled introspection x10 (Si-10), multi-candidate SQL sampling (Mcs-1, Mcs-10), no-AST ablation | AMBROSIA: 1,149 ambiguous questions, AllFound / precision / avg. unique SQLs. BIRD-Interact-Lite 300 tasks, 1,550 gold ambiguity terms: recall and precision of clarification questions via the benchmark's simulator encoder; NR | AMBROSIA AllFound 13.4 (precision 20.9, 6.9 SQLs) vs baseline 2.5 (Table 11). BIRD-Interact-Lite detection recall 72.4 (MiniMax-M2.5, Si-1 union Mcs-1), precision 90-97 (Table 5). NR 27.1 vs ReAct 24.3 on Qwen3.5-122B (Table 10) |
| AMBROSIA (150-question sample) + own request sets | Xu, Lin, Ma, "Text-to-SQL Models Make Choices Without Saying So" (arXiv 2611.04318v1, Nov 2026) (OPENED, first 100k) | Plain, Three samples, DtP (presumably Disambiguate-then-Parse; expansion not confirmed), Single answer; own: Decide-then-answer, Decide-then-search | 150 AMBROSIA test questions per model (90 amb, 60 unamb); 204 request sets over 12 DBs; cover (all readings returned), precision, LLM calls | AMBROSIA cover 54 (GPT-Sol + DtP, precision 43.7, 6.7 calls); own Decide-then-search 45 cover / 65.4 precision (Table 5) |
| AMBROSIA (225 amb + 225 unamb) | Nahum et al., "From Answers to Interpretations" (arXiv 2609.04543v1) (OPENED, first 100k) | Verbalized, #Clars (number of clarifications), Clarification Ensembling, Spectral decomposition | Binary detection AUROC (AUPRC in appendix, unread) | CO-SemEnt+Like 63.68 AUROC (GPT-OSS-120B); best baseline Verbalized 60.83 |
| AMBROSIA (400-sample subset) + ARCS | Hu et al., "ARCS" (arXiv 2610.09396v2) (OPENED, first 100k) | 28 zero-shot LLM configurations; conversational clarification with patience 1/3/5; unstructured disambiguation | ARCS 311 (or 331; paper inconsistent) tasks on 6 DBs; Full Recall, Perfect, EX; Ambrosia end-to-end EX only | ARCS Full Recall 61.09 (gpt-5 high), Perfect 13.83 (gemini-3-pro), EX_e2e 57.88 (gpt-5 medium) (Table 1). Ambrosia EX 80.00 with taxonomy (o4-mini, Table 2) |
| AMBROSIA | HEROSQL, arXiv 2512.22744 (appendix H.2 unread) | Prompt, CoT, ConfScore, COVE, TED on its main benchmarks | AUPRC / AUROC | UNVERIFIED |
| AmbiQT | Bhaskar et al., EMNLP 2023 (OPENED) | ChatGPT, Codex, RESDSQL, Flan-T5-3B, T5-3B beam, T5-3B top-k / nucleus / typical sampling | 3,046 examples; top-5 EitherInTopK, BothInTopK per type C/T/J/P | LogicalBeam BothInTopK 28.0 / 42.6 / 59.4 / 24.8; EitherInTopK 66.6 / 67.3 / 87.2 / 64.4 (Table 3) |
| AmbiQT | Qiu et al., expected information gain (arXiv 2507.06467) (PRIOR NOTES) | Random, Max Prob, Info Gain question selection | AmbiQT EX after interaction | EX 63.92 -> 65.26 |
| BIRD-Interact | Huo et al., ICLR 2026 Oral (PRIOR NOTES + GitHub README OPENED) | Frontier LLMs only | Full 600 / Lite 300; success rate, normalized reward; c-Interact and a-Interact | Full: c-Interact Gemini-2.5-Pro reward 20.92; a-Interact GPT-5 reward 25.52 |
| BIRD-Interact (filtered) + Spider-derived | Li et al., "Beyond Correctness" = PlanPool (arXiv 2610.02739v1) (OPENED, first 100k) | Naive, Read-All, Regenerate, Draft, Self-Reflection, Plan-Prompt | BIRD-Lite 171 of 300, BIRD-Full 225 of 600, Spider 297; EA, ambiguity Recall, GS, US, SF (silent failure), #Asks | PlanPool BIRD-Lite: EA 81.3, Recall 87.5, SF 8.2, 4.2 asks; BIRD-Full Recall 84.6; Spider Recall 94.3 (Table 2) |
| BIRD dev (as interactive disambiguation) | Yip et al., "Bridge" (arXiv 2611.17770v1) (OPENED, first 100k) | Sphinteract, CLEAR, AtomSQL, AmbiSQL | BIRD dev 1,534; EX_col after T turns; tokens per case | Bridge 77.38 vs Sphinteract 69.82 (T10), AmbiSQL 63.49, AtomSQL 55.67, CLEAR 52.87 |
| CLARITY | Sarwar et al., ACL 2026 Industry (arXiv 2604.22313) (OPENED, first 100k) | AmbiSQL, AmbiSQL-CT (with CLARITY exemplars); GPT-4o, GPT-4.1, GPT-5, Grok-3 Mini Fast, LLaMA-3.3; zero- vs few-shot | Spider 6,392 / BIRD 3,487 single-turn, ambiguous or unanswerable only; Detection Accuracy (DA), Match Accuracy (MA), EA | DA 98-100; best MA 62.2 (AmbiSQL-CT, Spider uni-facet column, Table 6); multi-facet MA 5.4-40.8 |
| ABISS | Sullutrone et al. (arXiv 2607.23340v2, Dec 2026, no venue) (OPENED, first 100k of 260k) | 10 LLMs zero-shot (Qwen3.5-122B, GPT-OSS-120B, Nemotron, Qwen3.8-Flash, Qwen2.5-Coder-32B, Qwen2.5-32B, Gemma-3-27B, Mistral-Small-24B, Qwen2.5-7B, Claude Haiku 5.5); modes GT / Predicted / Taxonomy-Only / Taxonomy-Free | Balanced eval subsets 988 (BIRD) and 1,066 (Spider); Rec. (3-way answerable / ambiguous / unanswerable), Cls. (13 subcategories), EX, feedback accuracy | Claude Haiku 5.5 Rec. 79.0 (BIRD) / 83.3 (Spider); Cls. 72.9 (Qwen3.8-Flash, BIRD) / 77.3 (Haiku, Spider) (Table 1) |
| PRACTIQ | Dong et al., NAACL 2025 (PRIOR NOTES) | LLMs with 0-3 shots per category; DIN-SQL for SQL | 2,812 conversations; 9-way category accuracy; clarification SQL EX | Claude 3.5 Sonnet 77.4 (oracle cell values) |
| MMSQL | Guo et al., arXiv 2412.17867 (PRIOR NOTES) | 8 LLMs zero-shot | 149 test rounds; 4-way Macro-F1, TDEX | GPT-4 Turbo 68.2 Macro-F1 |
| AmbiSQL's set | Ding et al., SIGMOD'26 demo (arXiv 2508.15276 v1 OPENED) | XiYan-SQL without AmbiSQL (no detection baseline) | 40 ambiguous queries from BIRD and TAG | Detection P / R / F1 87.2 / 89.1 / 88.2 (Table 2); SQL EM 42.5 -> 92.5 (Table 1) |

Supporting facts for the table:
- IntentRL split and Table 3 / 5 / 6 numbers. — [IntentRL HTML](https://arxiv.org/html/2511.10453)
- Disambiguate First Tables 1-9, filtering of AmbiQT to ~1.8K, Ambrosia* with 131 ambiguous test examples. — [Disambiguate First HTML](https://arxiv.org/html/2502.18448)
- AIR uses the same 440-question AMBROSIA test split and compares only against a prompt baseline and IntentRL; it calls IntentRL "SOTA". — [AIR HTML](https://arxiv.org/html/2610.24248)
- AIR Table 2: AIR averages 1.76 outputs per query, IntentRL 5.00 outputs (2.99 unique); queries with extra outputs: AIR 145 (33.0%), IntentRL 336 (76.4%). Table 3 perfect match: AIR 216 (49.1%) vs IntentRL 89 (20.2%), full DB. — [AIR HTML](https://arxiv.org/html/2610.24248)
- Two Surfaces: all tables quoted above; it explicitly declines AmbiSQL as a controlled baseline because AmbiSQL "supplies a predefined taxonomy and annotated exemplars"; it uses AMBROSIA "only as a cross-benchmark transfer check, not a supervised leaderboard target". — [VLDB AIDB 2026 PDF](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf)
- AmbiQT Table 3 full baseline rows (e.g. T5-3B beam BothInTopK 11.7 / 21.9 / 27.8 / 15.8; ChatGPT 22.7 / 37.3 / 15.6 / 8.9; nucleus sampling 2.5 / 7.1 / 1.7 / 3.0). — [AmbiQT HTML](https://arxiv.org/html/2310.13659)
- "Choices" Table 5 and its 90 / 60 AMBROSIA sample. — [arXiv 2611.04318](https://arxiv.org/html/2611.04318)
- "From Answers to Interpretations" AMBROSIA AUROC table. — [arXiv 2609.04543](https://arxiv.org/html/2609.04543)
- ARCS tables. — [arXiv 2610.09396](https://arxiv.org/html/2610.09396)
- PlanPool Table 2 and benchmark filtering. — [arXiv 2610.02739](https://arxiv.org/html/2610.02739)
- Bridge baselines and numbers. — [arXiv 2611.17770](https://arxiv.org/html/2611.17770)
- CLARITY Tables 3-7. — [arXiv 2604.22313](https://arxiv.org/html/2604.22313)
- ABISS sizes and Table 1. — [arXiv 2607.23340](https://arxiv.org/html/2607.23340)
- AmbiSQL v1 Tables 1-2. — [arXiv 2508.15276v1](https://arxiv.org/html/2508.15276v1)
- BIRD-Interact Full leaderboard. — [GitHub README](https://github.com/bird-bench/BIRD-Interact)

Conflicts and inconsistencies found (do not silently pick one):
- Number of AMBROSIA ambiguous questions: 1,277 in the AMBROSIA paper (prior notes); 1,149 in Two Surfaces; 1,139 in ARCS Table 3; "1K ambiguous" official test in Disambiguate First. The differences are probably the 10% few-shot reserve and data updates, but no source explains them. — [Two Surfaces](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf); [ARCS](https://arxiv.org/html/2610.09396); [Disambiguate First](https://arxiv.org/html/2502.18448)
- AmbiQT evaluation size differs per paper: 3,046 (original), ~1.8K (Disambiguate First), 1,954 (IntentRL), 1,911 (AIR). — sources as above.
- IntentRL's AMBROSIA numbers differ between its own paper (82.4 / 77.5 / 74.1, ambiguous questions only) and AIR's table (0.854 / 0.758 / All-Found 0.823, pooled over the 440 mixed questions). They are different aggregations, not directly comparable. — [IntentRL](https://arxiv.org/html/2511.10453); [AIR](https://arxiv.org/html/2610.24248)
- AmbiQT Table 3: this session's read labels the 28.0 / 42.6 / 59.4 / 24.8 row as execution match; the earlier notes labelled the same numbers exact match. Check the PDF before quoting the match type. — [AmbiQT HTML](https://arxiv.org/html/2310.13659)
- AmbiSQL: v1 contains Tables 1-2 with metrics; the fetch of the latest version reported no evaluation section at all. Cite v1 explicitly. — [v1](https://arxiv.org/html/2508.15276v1); [latest](https://arxiv.org/html/2508.15276)
- ARCS: 311 vs 331 tasks, and 23 vs 28 model configurations, inside the same paper. — [ARCS](https://arxiv.org/html/2610.09396)

### Inferences
- For a new detection paper, the comparison set a reviewer can name from the literature is short: (1) zero-shot LLM prompt, (2) few-shot LLM prompt, (3) plain fine-tuned model on the same training data (the "SFT" row), (4) Disambiguate First, (5) IntentRL, and optionally (6) AIR. IntentRL has released code and a 4B checkpoint (search snippet: github.com/saparina/intentRL, Hugging Face "IntentRL-Ambig-Text2SQL-4B"; UNVERIFIED by opening), which makes it the one learned baseline that is practical to rerun.
- On AMBROSIA the split to use is the 131 + 309 test split: three papers (Disambiguate First, IntentRL, AIR) share it, and it contains clear questions.
- SFT is a strong baseline that papers tend to under-sell: plain fine-tuning reaches 66.4 full coverage on Ambrosia* and 58.8 in the IntentRL paper, far above every prompting row.
- BIRD-Interact, CLARITY, ABISS, PRACTIQ, MMSQL have no inherited method baselines; a row of LLMs is the norm there.

### Gaps
- No citation-graph crawl was done; other 2025-2026 papers reporting on AMBROSIA / AmbiQT probably exist. Seen but not opened: "To RAG or Not to RAG ... Text-to-SQL Generation Under Ambiguity" (a search snippet mentions 72.6% full coverage with 300 Ambrosia training examples; ResearchGate returned 403), PRECISE-LLM (Zenodo record, snippet F1 0.675 / 0.657 on AMBROSIA, not peer reviewed), "Query Carefully" (arXiv 2512.21345), Hu et al. "Ambiguity in LLMs is a Concept-Missing Problem" (arXiv 2505.11679), HLR-SQL, SIMBA UQ. All UNVERIFIED.
- No paper other than the authors' own was found reporting numbers on PRACTIQ, MMSQL, CLARITY or ABISS.
- Sphinteract's own baseline table was not read (PDF unreadable by the tool).
- Appendices beyond 100k characters unread for IntentRL, ARCS, PlanPool, Bridge, CLARITY, ABISS, Choices, From Answers to Interpretations, HEROSQL.

## Q2. Which baseline methods recur, and how often

### Takeaway
Across the 15 papers whose experiments were opened, only the zero-shot LLM prompt is near-universal (12 of 15). Everything else is rare: few-shot 3, sampling-based 4, direct introspection 3, plain fine-tuning 2, beam search 2; LogicalBeam, chain of thought and multi-agent debate are not rerun as baselines by any later ambiguity paper opened here.

### Cited Findings
Count base: AMBROSIA, AmbiQT, Disambiguate First, IntentRL, AIR, Two Surfaces, Choices, From Answers to Interpretations, ARCS, PlanPool, Bridge, CLARITY, ABISS, AmbiSQL v1, BIRD-Interact (15 papers; sources in Q1). Counts are mine, from the baseline lists in Q1.

| Baseline method | Papers using it as a baseline (of 15) | Which |
|---|---|---|
| Zero-shot LLM prompt (incl. "ask for all readings") | 12 | AMBROSIA, AmbiQT (ChatGPT, Codex), Disambiguate First, IntentRL (IntentPrompt), AIR, Two Surfaces, Choices (Plain), ARCS, PlanPool (Naive), CLARITY, ABISS, BIRD-Interact |
| Few-shot LLM prompt | 3 | AMBROSIA (1-3 shot), Disambiguate First (3-shot), CLARITY. PRACTIQ also (prior notes) |
| Sampling several outputs / disagreement | 4 | AmbiQT (top-k, nucleus, typical sampling), Two Surfaces (Mcs-1, Mcs-10, Si-10), Choices ("Three samples"), From Answers to Interpretations (clarification ensembling, spectral) |
| Direct introspection ("is it ambiguous?" / verbalized) | 3 | AMBROSIA appendix G, Two Surfaces (Si-1), From Answers to Interpretations (Verbalized) |
| Plain fine-tuning on the same data (SFT) | 2 | Disambiguate First, IntentRL |
| Beam search top-k | 2 | AmbiQT, AMBROSIA (Two Surfaces only quotes AMBROSIA's beam row) |
| Disambiguate First / DisambigParse / DtP | 2 besides its own paper | IntentRL, Choices (as "DtP", expansion unconfirmed) |
| AmbiSQL | 2 besides its own paper | CLARITY, Bridge. Two Surfaces declines it |
| Self-correction / self-reflection | 2 | Disambiguate First, PlanPool |
| IntentRL | 1 besides its own paper | AIR |
| Sphinteract | 1 besides its own paper | Bridge (CLARITY cites but does not run it) |
| ReAct-style agent baseline | 2 | Two Surfaces, BIRD-Interact a-Interact |
| LogicalBeam | 0 besides its own paper | - |
| Chain of thought as a named baseline | 0 | (appears in HEROSQL's baseline list and in CLAMBER per prior notes) |
| Self-consistency over final answers, as named | 0 | Two Surfaces applies it to introspection only (Si-10, citing Wang et al.) |
| Multi-agent debate | 0 | AIR's own method is an anchor / adversary pair, not a baseline |
| CLEAR, AtomSQL | 1 | Bridge |

- Two Surfaces states that sampling-based detection and introspective prompting "are typically compared as alternatives" and that token log-probability confidence "is a poor fit" for SQL because probability mass is split across equivalent strings. — [VLDB AIDB 2026 PDF](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf)
- Sampling alone is weak on AmbiQT: nucleus sampling BothInTopK 2.5 / 7.1 / 1.7 / 3.0 vs beam 11.7 / 21.9 / 27.8 / 15.8. — [AmbiQT HTML](https://arxiv.org/html/2310.13659)
- "Three samples" barely helps on AMBROSIA: Sonnet cover 26 -> 31, GPT-Sol 18 -> 24. — [arXiv 2611.04318](https://arxiv.org/html/2611.04318)

### Inferences
- The field has no fixed baseline list; the expected set is defined more by family than by name: a prompt family (zero-shot, few-shot), a sampling family, an introspection family, a fine-tuned family, plus the one or two named systems for the benchmark at hand (Disambiguate First and IntentRL for AMBROSIA / AmbiQT; AmbiSQL and Sphinteract for interactive settings).
- LogicalBeam, chain of thought and debate can be skipped without breaking convention; including them is extra, not expected.

### Gaps
- Counts cover only the 15 opened papers; they are not a census of the field.
- PRACTIQ, MMSQL, TrustSQL, CLAMBER, Qiu et al. were not re-opened, so they are not in the count.

## Q3. Evaluations that include clear questions and report a false-alarm rate or binary score

### Takeaway
Very few papers score a per-question ambiguous / clear decision. The exact published binary numbers on AMBROSIA are: Llama3-70B accuracy 81.2 on ambiguous vs 26.1 on unambiguous (AMBROSIA appendix), and AUROC 52.7-63.7 on a balanced 225 / 225 sample (uncertainty paper). The main chain (IntentRL, AIR) reports over-generation only indirectly, through precision on unambiguous questions or the share of queries with extra outputs.

### Cited Findings
- AMBROSIA, Appendix G, Table 7: zero-shot Llama3-70B asked Yes / No whether the question is ambiguous: 81.2% correct on ambiguous, 26.1% on unambiguous; the model labels questions ambiguous "in approximately 80% of cases". Only one model; no precision / F1. — [AMBROSIA HTML](https://arxiv.org/html/2406.19073)
- "From Answers to Interpretations": AMBROSIA 225 ambiguous + 225 unambiguous, binary detection AUROC. Verbalized 58.22 / 60.83 / 57.20; #Clars 52.73 / 47.49 / 54.32; Clarification Ensembling 56.45 / 58.30 / 57.55; Spectral 54.14 / 55.35 / 58.81; CO-SemEnt 61.38 / 62.79 / 61.32; CO-SemEnt+Like 61.54 / 63.68 / 62.35 (Claude Sonnet 4.5 / GPT-OSS-120B / Llama-3.2-90B). — [arXiv 2609.04543](https://arxiv.org/html/2609.04543)
- IntentRL, Table 3, unambiguous test questions (n = 309): recall 88.7, precision 74.7 (SFT 77.7 / 74.7; IntentPrompt 235B instruct 74.1 / 57.8). The paper says the model "sometimes treats unambiguous questions as ambiguous"; it gives no explicit rate. — [IntentRL HTML](https://arxiv.org/html/2511.10453)
- AIR, Table 2 (440 mixed questions, full DB): queries with extra outputs AIR 145 (33.0%) vs IntentRL 336 (76.4%); no split by ambiguous / unambiguous and no binary metric. — [AIR HTML](https://arxiv.org/html/2610.24248)
- Disambiguate First, Table 5: coverage on the unambiguous Ambrosia subset 77.9 (ours), 75.1 (interpretation prompt), 44.5 (SFT), 35.9 (0-shot); extra queries are not penalised; the authors state the method does not decide whether a question is ambiguous. — [Disambiguate First HTML](https://arxiv.org/html/2502.18448)
- "Choices": on 204 specific (clear) requests, "at most one of 204 responses per model calls the choice open" (at most about 0.5%); on AMBROSIA, precision on the 60 unambiguous questions is the reported control (e.g. Sonnet Plain 49.1, Single answer 65.0). — [arXiv 2611.04318](https://arxiv.org/html/2611.04318)
- ABISS: answerable questions are 9.4% (BIRD) / 9.2% (Spider) of the data and two of 13 balanced subcategories; the score is 3-way recognition (answerable / ambiguous / unanswerable), best 79.0 / 83.3 (Claude Haiku 5.5). No false-alarm or clarification rate on answerable questions is reported. — [arXiv 2607.23340](https://arxiv.org/html/2607.23340)
- CLARITY: no clear questions at all; Detection Accuracy is 98-100% for AmbiSQL, so it cannot show false alarms. — [arXiv 2604.22313](https://arxiv.org/html/2604.22313)
- AmbiSQL v1: all 40 queries are ambiguous; precision 87.2 is over detected ambiguity items, not over questions; precision is not formally defined. — [arXiv 2508.15276v1](https://arxiv.org/html/2508.15276v1)
- Two Surfaces (all 300 tasks ambiguous): precision = (matched + valid) questions / generated questions = 87-98%; the sampling probe emits at least one clarification on 98.8-100% of tasks (Table 2), i.e. it always asks. — [VLDB AIDB 2026 PDF](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf)
- PlanPool: no false-alarm rate; reports 2.9 non-critical and 1.8 unanswerable questions per query next to 4.8 matching ones (BIRD-Lite, k = 10), and #Asks per task. — [arXiv 2610.02739](https://arxiv.org/html/2610.02739)
- Bridge: all 1,534 BIRD dev questions go through clarification (2.33 clarification questions per case at turn 1); CLEAR "detects and resolves ambiguity in only 84 of the 1,534 cases". No detection metric. — [arXiv 2611.17770](https://arxiv.org/html/2611.17770)
- From prior notes, not re-opened: PRACTIQ human binary agreement 93.75% and 9-way model accuracy up to 77.4%; MMSQL 4-way Macro-F1 68.2; TriageSQL 5-way F1 about 60. — [PRACTIQ](https://arxiv.org/html/2410.11076v1); [MMSQL](https://arxiv.org/html/2412.17867v4)

### Inferences
- Derived, not published: AMBROSIA's 26.1% accuracy on unambiguous questions equals a 73.9% false-alarm rate for the Yes / No prompt.
- No paper publishes binary precision / recall / F1 with a false-alarm rate for a GPT-4-class or fine-tuned detector on the 131 + 309 AMBROSIA split. A new paper reporting this would be first, and should also report the standard recall / precision / full coverage so it can sit in the existing chain.
- Interactive benchmarks (BIRD-Interact, CLARITY, AmbiSQL's set) contain no clear questions, so "always ask" is never penalised there; the cost shows up only as #Asks or tokens.

### Gaps
- HEROSQL's AUPRC / AUROC on AMBROSIA (appendix H.2) and the AUPRC appendix of the uncertainty paper were not reached.
- How the 225 / 225 sample was drawn from AMBROSIA was not extracted.
- No false-alarm measurement on plain Spider dev / BIRD dev was found in any opened paper.

## Q4. Is there an accepted protocol for turning k returned SQLs into a detection decision?

### Takeaway
No. No opened paper defines or validates a rule such as "more than one output means ambiguous". The shared practice is only the step before it: execute every returned SQL, merge those with identical results, and score the surviving set against the gold set with recall and precision.

### Cited Findings
- IntentRL: the gold label is defined by answer count (one gold answer = unambiguous, more than one = ambiguous); the model makes no separate binary decision, and extra outputs on an unambiguous question only lower precision. — [IntentRL HTML](https://arxiv.org/html/2511.10453)
- Disambiguate First: duplicates with identical execution results are filtered; the method "does not explicitly decide whether a question is ambiguous". — [Disambiguate First HTML](https://arxiv.org/html/2502.18448)
- AIR: the adversary is skipped when anchor confidence >= 0.95 and its alternative dropped when confidence < 0.5; then execution pruning keeps only interpretations whose results are "distinct from all others"; clarification is produced only when more than one survives. The paper does not evaluate this as a classifier; its threshold sweep reports precision 0.705 -> 0.862 and recall 0.827 -> 0.722 as the threshold goes 0 -> 1.0. — [AIR HTML](https://arxiv.org/html/2610.24248)
- Two Surfaces (AMBROSIA transfer): "All generated SQLs are executed against the database and one representative SQL per distinct execution result is kept as the final set"; reports average unique SQLs (2.0 to 6.9) but no decision rule. For sampling it clusters by structural AST similarity (sqlglot fingerprints, weighted Jaccard) and finds the clustering recall-neutral versus showing raw SQLs. — [VLDB AIDB 2026 PDF](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf)
- "Choices": Decide-then-answer first lists interpretations in one LLM call; one listed = answer once, otherwise one call per interpretation (up to four), failing SQL dropped, identical results merged. For the "Three samples" baseline the paper does not say how samples become a decision. — [arXiv 2611.04318](https://arxiv.org/html/2611.04318)
- "From Answers to Interpretations": avoids a hard rule; uses a continuous score (entropy over clusters of clarifications, or mutual information between answer and clarification) and reports AUROC. The raw count of clarifications (#Clars) is near chance: 47.49-54.32 AUROC. — [arXiv 2609.04543](https://arxiv.org/html/2609.04543)
- AMBROSIA: detection is a separate Yes / No prompt, not derived from the number of SQLs. — [AMBROSIA HTML](https://arxiv.org/html/2406.19073)

### Inferences
- The defensible conversion for k-output baselines is: execute, deduplicate by execution result, flag ambiguous when at least two distinct results remain. It matches how the gold label is defined (IntentRL) and how AIR and Two Surfaces prune. It must be stated as the paper's own protocol, since nobody has published it as a detection rule.
- Two cautions are already in the literature: counting alone is a weak score (#Clars near chance), and systems tuned for recall over-generate (IntentRL extra outputs on 76.4% of queries in AIR's rerun), so this rule will give such baselines a high false-alarm rate. Reporting a threshold-free score (AUROC over number of distinct results or over a confidence) next to the hard rule avoids the charge of an unfair threshold.

### Gaps
- No paper was found that compares conversion rules (count > 1, distinct results > 1, entropy threshold) for detection on text-to-SQL.

## Q5. Shared-task style leaderboards

### Takeaway
BIRD-Interact is the only live leaderboard found, and its public tables hold only base LLMs run by the benchmark team; no third-party method entry was visible. No 2026 workshop shared task on ambiguous text-to-SQL was found. AMBROSIA and AmbiQT have no leaderboard that I could find; comparison is by paper tables.

### Cited Findings
- BIRD-Interact-Full, c-Interact (normalized reward, average cost per task): Gemini-2.5-Pro 20.92 ($0.04), O3-Mini 20.27, Claude-Sonnet-4 18.35, Qwen-3-Coder-480B 17.75, Deepseek-Chat-V3.1 15.15, Claude-Sonnet-3.7 13.87, GPT-5 12.58. — [GitHub README](https://github.com/bird-bench/BIRD-Interact)
- BIRD-Interact-Full, a-Interact: GPT-5 25.52 ($0.24), Claude-Sonnet-4 23.28, Claude-Sonnet-3.7 17.45, Gemini-2.5-Pro 17.33, O3-Mini 16.43, Deepseek-Chat-V3.1 13.47, Qwen-3-Coder-480B 10.58. — [GitHub README](https://github.com/bird-bench/BIRD-Interact)
- The README has no Lite or Mini table and lists no third-party submissions; latest news items: ICLR 2026 Oral acceptance (2026-02-08) and a Google ADK implementation (2026-03-29). — [GitHub README](https://github.com/bird-bench/BIRD-Interact)
- The project site has leaderboard columns (rank, model / method, institute, date, user simulator, efficiency, success rate) and a filter for "Other / Submitter Simulators", and says custom agent scaffolds may be submitted, but the rows did not render in the fetched page; latest dated news item 2026-04-26. It states reasoning models solve about 24% (c-Interact) and 18% (a-Interact) of Lite tasks. — [bird-interact.github.io](https://bird-interact.github.io/)
- Third-party method results on BIRD-Interact exist only in papers, on different subsets: Two Surfaces on Lite 300 in stress mode (NR 27.1, Qwen3.5-122B) and PlanPool on filtered 171 / 225 tasks with its own metrics. — [Two Surfaces](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf); [PlanPool](https://arxiv.org/html/2610.02739)
- Two Surfaces reports that BIRD-Interact's released single-label simulator encoder under-credits masked-knowledge ambiguity (recall 20-30% rises to 72-86% with a multi-label encoder), so detection recall measured through that encoder depends on the encoder version. — [VLDB AIDB 2026 PDF](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf)
- A search for a 2026 workshop shared task on ambiguous text-to-SQL clarification returned benchmark and workshop papers only (BIRD-Interact, CLARITY, Two Surfaces), no task or leaderboard. — search, no primary page

### Inferences
- There is no leaderboard a detection paper is expected to enter. BIRD-Interact numbers are not comparable across papers unless the same subset, budget mode and simulator encoder are used.

### Gaps
- The live BIRD-Interact site rows (possibly newer models and third-party entries after April 2026) could not be read; the README tables may be stale.
- Papers with Code pages and the AMBROSIA project site were not checked this session.
- No OpenReview reviewer comments were retrieved, so "what reviewers ask for" remains inferred from what papers run.
