# Model-agnostic LLM pipelines for ambiguity detection / resolution in text-to-SQL (state as of December 2026)

Verification tags used below.
- [FULL] = full text read in this session (arXiv HTML, or PDF text extracted locally).
- [PART] = arXiv HTML read through a summarising fetch tool that only covered the first 100k characters; appendix content may be missing; table cells could contain transcription slips.
- [ABS] = abstract / landing page only.
- [NOTES] = taken from the earlier project notes (`Text to SQL ambiguity literature/methods.md`, `Intent space ontology and ambiguity SOTA/sota_methods_numbers.md`), which tagged them as read there; NOT re-opened in this session.
- UNVERIFIED = could not be opened.
- Repository existence and licence were checked through the GitHub API on 2026-12-11 ("licence: none detected" means GitHub reports no licence file it recognises).

Terms. "AllFound" / "full coverage" = share of ambiguous questions for which every gold interpretation's execution result is among the system's outputs. "NR" (normalised reward, BIRD-Interact) = 0.7 x phase-1 success + 0.3 x phase-2 success. "c-Interact" = BIRD-Interact's fixed conversational protocol; "a-Interact" = its ReAct-style agentic protocol with an action budget. "EX_col" (Bridge) = execution accuracy that ignores output column order.

## Q1. Which pipelines exist? (one entry per method)

### Takeaway
There are about fifteen backbone-agnostic prompting/agentic pipelines. They fall into four families: (a) taxonomy-prompted introspection (AmbiSQL, Sphinteract SRA, PRACTIQ/CLARITY-style classification), (b) interpretation enumeration then execution-based de-duplication (AIR, Disambiguate-First, IntentPrompt, SpecBridge Decide-then-answer, Two Surfaces on AMBROSIA), (c) SQL-sampling disagreement (Two Surfaces Mcs-1/Mcs-10, DisGuAD, EIG), (d) interactive agents on BIRD-Interact (ReAct baseline, PlanPool, PASCAL, Bridge). Only AIR, IntentPrompt/Disambiguate-First, SpecBridge and Two Surfaces report on AMBROSIA; only AIR, Disambiguate-First, IntentPrompt and EIG report on AmbiQT.

### Cited Findings

**1. AIR: "Probing Ambiguity: Adversarial Intent Resolution for Robust Text-to-SQL"**, Youbing Yin, Xujun Peng, Muhammad S. Uddin, Erin Babinsky, Daben Liu, Anoop Kumar (Capital One). arXiv 2610.24248v1, Oct 2026, no venue. [PART] — [arXiv HTML](https://arxiv.org/html/2610.24248v1)
- Pipeline: (1) Anchor agent, 1 call: most likely interpretation + confidence; if confidence >= 0.95 the Adversary is skipped. (2) Adversary agent, 1 call per round: gets question, context and all earlier interpretations as negative constraints, returns whether an alternative exists + confidence; alternatives with confidence < 0.5 are dropped; repeat until no new alternative or K = 5 interpretations. (3) SQL generation, 1 call per interpretation, up to 3 attempts with the error message. (4) Execution-based pruning: run every SQL on the full database, drop pairs whose result sets have an empty symmetric difference. (5) Synthesizer, 1 call: contrastive clarification text from the kept interpretations and their results.
- Calls per question: 1 + (0..5) + (1..5, each up to 3 tries) + 1; no total reported. Median latency about 40 s (Anchor ~9 s, Adversary ~22 s, SQL ~6 s, Synthesizer ~5 s), serial Bedrock calls.
- Context: two settings, schema-only or full DB (schema + data) in the prompts; execution on the real DB is used in both. Five shared few-shot examples from AMBROSIA (scope, attachment, vagueness, one non-ambiguous). Temperature 0, DSPy.
- Backbones: Claude Sonnet 4.5, Gemma 4 26B A4B, gpt-oss-20b.
- Data: AMBROSIA test 440 (131 ambiguous / 309 unambiguous); AmbiQT preprocessed validation 1,911.
- Table 1 (AMBROSIA, whole 440 set; Recall / Precision / F1 / One-Found / All-Found). Full DB: Prompt baseline Sonnet 4.5 .697/.592/.610/.797/.590; IntentRL .854/.758/.786/.886/.823; AIR-Sonnet .818/.707/.729/.880/.758; AIR-Gemma .804/.584/.640/.876/.729; AIR-gpt-oss .759/.728/.718/.845/.673. Schema-only: Prompt .610/.539/.548/.698/.520; IntentRL .691/.589/.618/.723/.664; AIR-Sonnet .757/.658/.679/.813/.701; AIR-Gemma .750/.518/.578/.820/.682; AIR-gpt-oss .648/.642/.626/.728/.568.
- Table 2 (AMBROSIA full DB): outputs per query 1.76 (AIR) vs 5.00 (IntentRL); queries with extra outputs 145 (33.0%) vs 336 (76.4%). Table 3 perfect match: AIR 204 (46.4%) schema-only, 216 (49.1%) full DB; IntentRL 102 (23.2%) / 89 (20.2%).
- Table 4 (AmbiQT, R/P/F1/One/All): full DB IntentRL .695/.590/.594/.866/.525, AIR-Sonnet .650/.758/.686/.862/.439; schema-only IntentRL .684/.549/.570/.842/.527, AIR .642/.743/.675/.847/.436.
- Threshold sweep (Figure 3): adversary threshold 0.75, full DB: F1 .764, R .817, P .759.
- Code: no repository stated. Prompts for Anchor, Adversary and SQL agents are in Appendix A; the Synthesizer prompt is not listed. Reimplementation: moderate (3 prompts given, thresholds given, few-shot examples not fully listed).

**2. Two Surfaces: "Two Surfaces of Ambiguity: Complementary Detection for Text-to-SQL"**, Leonhard Liu, Patrick K. Erdelt (Berliner Hochschule für Technik). VLDB 2026 Workshop AIDB. [FULL, PDF text extracted locally] — [PDF](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf)
- Four detectors, all sharing one neutral instruction ("List every ambiguity you can identify") and the same inputs: user question, database schema, column meanings, external knowledge base. No sample rows and no execution in detection.
  - Si-1 (self-introspection): 1 call, temperature 0; lists ambiguous terms and one clarification question each. No SQL.
  - Si-10: Si-1 ten times at temperature 0.7 + 1 LLM de-duplication call (11 calls); about 9-12 questions per sample.
  - Mcs-1: 1 high-temperature call (1.0-1.3) asked to "produce 10 different SQL interpretations", sqlglot parse, greedy clustering by weighted Jaccard over structural fingerprints (tables, WHERE predicates, aggregations), then 1 analysis call at temperature 0 that sees cluster representatives + which slots differ and writes the clarification questions (2 calls).
  - Mcs-10: same, but 10 independent SQL samples at temperature 0.7 + 1 analysis call (11 calls). This is the semantic-entropy idea with AST equivalence.
  - Union Si-1 ∪ Mcs-1: pool the questions (3 calls); recommended setting.
- Backbones: GLM-4.5-Air (106B/12B active), MiniMax-M2.5 (230B/10B), Qwen3.5-122B (122B/10B), Gemini 3.1 Flash Lite.
- Data: BIRD-Interact-Lite, 300 tasks, 18 databases, 1,550 ground-truth ambiguity terms (826 intent-level, 459 implementation-level, 265 masked-knowledge). Every task is ambiguous. Each generated clarification question is judged by BIRD-Interact's released user-simulator encoder: matched / valid / rejected. Recall = matched terms / all terms; precision = (matched + valid) questions / generated questions.
- Table 5 (term-level recall %, GLM / MiniMax / Qwen / Gemini; tokens in k in/out; questions per sample; precision range): Si-1 61.5 / 62.8 / 57.4 / 56.6 (9.7/0.3; 6-8 Q; prec 91-98); Mcs-1 59.8 / 66.0 / 52.6 / 47.2 (10.7/2.2; 6-9; 90-96); Mcs-10 61.7 / 64.1 / 52.6 / 47.1 (98.8/2.5; 4-6; 89-95); Si-1 ∪ Mcs-1 70.1 / 72.4 / 66.1 / 61.4 (20.3/2.4; 12-17; 90-97); Si-10 67.0 / 69.5 / 63.3 / not run (97.1/2.4; 9-12; 87-95).
- Table 9 (recall by category, GLM/MM/Qwen): intent Si-1 90.0/91.9/85.2, Mcs-1 84.6/91.0/76.2; implementation Si-1 31.6/30.3/28.3, Mcs-10 39.6/41.8/29.3. AST clustering ablation: no consistent effect.
- Table 10 (BIRD-Interact-Lite a-Interact, stress mode, NR): GLM ReAct 13.0, Si-1 20.4, union 20.2; MiniMax 17.9, 24.6, 25.2; Qwen 24.3, 26.4, 27.1. (The repository README, per the earlier notes, lists 18.2 for the MiniMax baseline; the paper's Table 10 says 17.9.)
- Table 11 (AMBROSIA, 1,149 ambiguous questions only; AllFound / precision / avg. unique SQLs), Qwen3.5-122B: baseline 2.5 / 45.2 / 2.0; Si-1 7.2 / 44.5 / 2.3; Si-1 ∪ Mcs-10 9.4 / 38.0 / 3.4; Si-1 ∪ Mcs-1 13.4 / 20.9 / 6.9. On AMBROSIA the pipeline enumerates interpretations, writes one SQL each, executes all, keeps one SQL per distinct result.
- Code: https://github.com/BHT-Math/text2sql-ambiguity-detection exists (76 files, last push 2026-10-06; includes `src/ambrosia/` and `src/bird_interact/`, run scripts, REPRODUCING.md). Licence: none detected by GitHub (the earlier notes recorded Apache-2.0 from the README; conflict, check the repository before reuse). Reimplementation from paper alone: easy (single prompts, exact temperatures and thresholds), and the code is there.

**3. AmbiSQL: "AmbiSQL: Interactive Ambiguity Detection and Resolution for Text-to-SQL"**, Zhongjun Ding, Yin Lin, Tianjing Zeng, Rong Zhu, Bolin Ding, Jingren Zhou (Alibaba). arXiv 2508.15276 (v1 Aug 2025, v2 Mar 2026); demo, SIGMOD 2026 per abstract and page header ("May 31-June 5, 2026, Bengaluru"). [FULL for v1 and v2 pages] — [v1](https://arxiv.org/html/2508.15276v1), [v2](https://arxiv.org/html/2508.15276v2)
- Pipeline: (1) one detection call with in-context examples: prompt holds the ambiguity definition and a two-level taxonomy (database-sourced: AmbiSchema, AmbiValue, AmbiIntent, called "AmbiView" in the released prompt; LLM-sourced: AmbiSource, AmbiContext, AmbiFallacy, AmbiRef); output = list of ambiguous phrases, each with labels and a multiple-choice clarification question (options from schema / database snippets, plus "Abstain" and "Others"); (2) user answers stored in a taxonomy-organised preference tree; (3) query rewrite, then detection re-run until no ambiguity remains; (4) rewritten question goes to XiYan-SQL.
- Context: question, database schema, optional evidence (released prompt: "Given a user question, database schema, and optional evidence"). Calls per question: not stated (at least 1 detection call per round).
- Backbones: v1 says "All experiments are conducted using GPT-4o"; the released `llm_caller.py` supports qwen3-235b-a22b-instruct-2507, claude-sonnet-4-5, gpt-5, gemini-2.5-pro. — [repo file](https://github.com/JustinzjDing/AmbiSQL/blob/HEAD/ambisql/utils/llm_caller.py)
- Data: 40 ambiguous queries from BIRD and TAG with human-annotated ambiguity categories; no unambiguous questions described.
- v1 Table 2 (detection precision / recall / F1): overall 87.2 / 89.1 / 88.2; DB-related 83.9 / 92.9 / 88.1; unclear schema reference 84.2 / 88.9 / 86.5; unclear value reference 80.0 / 100.0 / 88.9; missing SQL keywords 100 / 100 / 100; LLM-related 93.8 / 83.3 / 88.2. v1 Table 1 exact match, XiYan-SQL alone vs with AmbiSQL: 42.5 -> 92.5 average; TAG 20.0 -> 85.0; BIRD 75.0 -> 100.0. These numbers are not on the v2 page.
- Code: https://github.com/JustinzjDing/AmbiSQL exists, Apache-2.0, last push 2026-03-27; contains the full detection prompt (`ambisql/prompts/ambiguity_detection_prompt.py`), question-generation and preference-tree prompts. Reimplementation: easy with the repository (prompts are public); from the 4-page demo paper alone: hard.
- Third-party re-runs: CLARITY (AmbiSQL as the only detection baseline; see Q3) and Bridge (BIRD-dev, EX_col 63.49 at 20.27K tokens per case) — [CLARITY](https://arxiv.org/html/2604.22313) [NOTES], [Bridge](https://arxiv.org/html/2611.17770) [PART].

**4. Sphinteract: "Sphinteract: Resolving Ambiguities in NL2SQL Through User Interaction"**, Fuheng Zhao, Shaleen Deep, Fotis Psallidas, Avrilia Floratou, Divyakant Agrawal, Amr El Abbadi. PVLDB 18(4), 2025, DOI 10.14778/3717755.3717772. [FULL, PDF text extracted locally, tables partly garbled] — [PDF](https://www.vldb.org/pvldb/vol18/p1145-zhao.pdf)
- Pipeline: (1) initial SQL with the DAIL-SQL prompt (schema with PK-FK only; "Data values are not provided"); a SQL exception gets one repair call; (2) SQL and its execution output shown to the user, who accepts or rejects; (3) on rejection, the SRA prompt (one call): Summarize what is clear from earlier answers and incorrect queries; Review whether AmbQuestion, AmbColumn, AmbOutput, AmbValue remain, each category individually; Ask one multiple-choice clarification question (three closed options + one open); (4) regenerate SQL with the feedback; at most four interaction rounds (at most five SQLs). Variants: Simple (yes/no feedback only), CQs (always asks), CQs & ES (early stop: the LLM may declare that no ambiguity remains).
- The trigger for asking is the user's rejection of the SQL (in the experiments: gold-SQL mismatch), not a question-level detector. The only "clear" decision is the early-stop output of CQs & ES.
- Backbones: gpt-3.5-turbo, gpt-4-turbo-preview, temperature 0.
- Data: KaggleDBQA 208 questions (272 minus 64 used for the user study); BIRD dev 1,534, without hints unless stated.
- Table 2 (zero-shot, execution accuracy after 0..4 rounds), GPT-4 Turbo: Kaggle CQs 29.33 -> 71.63 (+42.30), CQs & ES -> 59.62; BIRD CQs 32.07 -> 58.93 (+26.86), CQs & ES -> 53.00. GPT-3.5: Kaggle CQs 26.44 -> 53.85; BIRD 28.03 -> 39.63. Best few-shot (Table 5): Kaggle 82.7, BIRD 66.7 with GPT-4 Turbo. With BIRD hints (Table 6): CQs 67.1 / 68.1 (GPT-4 Turbo, zero-/three-shot rows).
- Code: https://github.com/ZhaoFuheng/Sphinteract exists, MIT, last push 2024-11-02; two notebooks (zero-shot, few-shot), `query_module.py`, experiment logs on Google Drive with full SRA prompts per question. Reimplementation: easy.
- Third-party re-run: Bridge (Qwen3.5-27B online model, BIRD-dev no evidence): Sphinteract EX_col 65.78 at 4 turns (10.20K tokens), 68.32 at 6, 69.82 at 10 [PART] — [Bridge](https://arxiv.org/html/2611.17770)

**5. DisGuAD: "Asking What Matters: Disagreement-Guided Ambiguity Detection for Interactive Text-to-SQL"**, Su Dong, Jiayan Lin, Yujia Liu, Zijin Hong, Qinggang Zhang, Feiran Huang, Xiao Huang. arXiv 2611.21645v1 (page date 14 Oct 2026; the date and the 2611 identifier disagree), no venue. [PART; last 2k chars unread] — [arXiv HTML](https://arxiv.org/html/2611.21645)
- Pipeline per clarification turn: (1) 1 call: query-term inventory (spans with a coarse ambiguity category and priority hint) from question, database name, schema, visible external knowledge, heuristic term candidates; (2) 1 call: exactly K = 8 contrasting SQL interpretations, two per probe family (SUB sub-goal contrast, REL relational route, DEF definition-sensitive, CF single-axis counterfactual); SQL is not executed; (3) deterministic: parse and canonicalise each SQL into components, compare all 28 pairs; (4) vote: differences mapped to six SQL ambiguity types; (5) 1 call: map recurring differences to user-facing ambiguities with importance, askability, base priority; (6) score = base priority + weighted four binary features; (7) pick the top unasked target, realise the question by template. 3 LLM calls per turn.
- Backbones: DeepSeek-V4-Flash, GPT-5.6-Luna (same model as system, user simulator and ambiguity module).
- Data: BIRD-Interact Lite and Full, c-Interact.
- Table 1 (phase-1 success / follow-up success / reward). DeepSeek, Lite: original policy 43.00 / 28.00 / 38.50, DisGuAD 50.67 / 31.33 / 44.87; Full: 29.00 / 16.50 / 25.25 vs 33.83 / 21.00 / 29.98. GPT-5.6-Luna, Lite: 30.00 / 18.33 / 26.50 vs 40.67 / 23.33 / 35.47; Full: 21.67 / 12.17 / 18.82 vs 26.67 / 15.17 / 23.22. As a plug-in for DAIL-SQL and DIN-SQL, up to +13.97 reward.
- Table 2 (BIRD-Interact-Full, coverage of critical ambiguities, all turns): DeepSeek 48.62 -> 82.75; GPT-5.6-Luna 45.76 -> 85.14; repeat rate 7.38 -> 6.14 and 11.17 -> 5.85.
- Code: none linked. Prompts in Appendix C (inventory, probes, mapping, question templates); the feature weights are not given numerically. Reimplementation: moderate.

**6. SpecBridge / Decide-then-answer: "Text-to-SQL Models Make Choices Without Saying So"**, Yichen Xu (UC Berkeley), Shipei Lin, Chenhao Ma (CUHK-Shenzhen). arXiv 2611.04318v1, 3 Nov 2026, no venue. [PART; last 59k chars unread] — [arXiv HTML](https://arxiv.org/html/2611.04318)
- SpecBridge itself is a data-construction pipeline, not a detector: it builds "request sets" of three requests that differ in one calculation choice (specific for reading A, specific for reading B, open). 307 generated, 232 kept after review by two authors, 204 used; 12 databases (four each from Spider, BIRD dev, LiveSQLBench).
- Evaluated method: default is one call whose prompt asks for SQL, a statement of any consequential unstated assumption, and SQL for other supported interpretations; context = schema and documentation, no tools (optional exploration mode: up to six rounds of five queries). "Decide-then-answer" (Section 7.2) first decides whether the request is open, then answers each reading; compared with "Single answer" and "Clarifying question".
- Backbones: Claude Haiku 4.5, Claude Sonnet 5.5, GPT-6 Sol, GPT-6 Luna.
- Numbers: open requests get both readings in 15-58% of sets where the model can compute both (Sonnet 58, GPT-Sol 48, Haiku 31, GPT-Luna 15). Table 5, share of items with all interpretations covered, Single answer -> Decide-then-answer: Sonnet 9 -> 32% (AMBROSIA) and 0 -> 78% (request sets); GPT-Sol 8 -> 37% and 0 -> 62%. Precision change -0.3 ± 3.7 (AMBROSIA) and +4.4 ± 2.0 (request sets). AMBROSIA sample: 150 test questions per model (90 ambiguous, 60 unambiguous), 60 for development.
- Code and data: https://github.com/Xyc-arch/specbridge-artifact exists, MIT, last push 2026-10-31. Reimplementation: easy for the prompt; the exact Decide-then-answer prompt was not seen in the part read.

**7. Disambiguate First, Parse Later** (Saparina, Lapata; Findings of ACL 2025; arXiv 2502.18448). [NOTES] — [arXiv HTML](https://arxiv.org/html/2502.18448v2)
- Pipeline: Llama-3.1-8B zero-shot default interpretations -> LoRA "infilling" Llama-3.1-8B adds missing interpretations (this step is trained, so the full system is not training-free) -> Qwen2.5-Coder-32B parses each interpretation to SQL -> execution to de-duplicate.
- Original paper Table 1: AmbiQT single coverage 92.3, AllFound 53.2, recall 72.8, precision 38.2; AMBROSIA 84.4, 18.8, 51.9, 24.2; without infilling AllFound 26.0 / 16.9. IntentRL's re-run on the 131-question AMBROSIA test: recall 59.7, precision 26.3, full coverage 30.5.
- Code: https://github.com/saparina/disambiguate-then-parse exists, MIT.

**8. IntentPrompt (prompt-only baseline of the IntentRL paper, "Reasoning About Intent for Ambiguous Requests", arXiv 2511.10453).** [NOTES] — [arXiv HTML](https://arxiv.org/html/2511.10453v4)
- One call that outputs several interpretation-SQL pairs. AMBROSIA 131 ambiguous (recall / precision / full coverage): Qwen3-4B-Instruct 22.5 / 30.8 / 3.8; Qwen3-235B Instruct 46.2 / 48.9 / 18.3; 235B Thinking 37.3 / 37.8 / 12.2. On the 309 unambiguous: 235B Instruct recall 74.1, precision 57.8. AmbiQT: 235B Instruct 60.5 / 63.2 / 38.2.
- IntentRL itself (RL-trained 4B, AMBROSIA ambiguous 82.4 / 77.5 / 74.1; unambiguous 88.7 / 74.7) is a trained model, not a pipeline, but it is the number every 2026 pipeline compares against. Repository https://github.com/saparina/intentRL exists (licence: none detected).

**9. Interactive EIG: "Interactive Text-to-SQL via Expected Information Gain for Disambiguation"**, Luyu Qiu, Jianing Li, Chi Su, Lei Chen. arXiv 2507.06467v1, Jul 2025; PVLDB template with unfilled placeholders, no confirmed venue. [FULL] — [arXiv HTML](https://arxiv.org/html/2507.06467)
- Pipeline: LLM (GPT-4 named as example) or beam search gives n candidate SQLs with normalised probabilities -> SQL-aware token comparison turns divergent elements (column/aggregate, WHERE, JOIN path, GROUP/ORDER BY) into decision variables -> pick the variable with maximal expected information gain -> ask -> drop inconsistent candidates, renormalise -> stop when top-candidate confidence exceeds a threshold (value not given) or no decision variable remains. Context: question + schema.
- No separate detector; a clear question is one whose candidates do not diverge.
- Numbers: Table 1, Spider "ambiguous" subset (290 examples with top confidence < 0.7): EIG EM 38.3 / EX 76.6 vs information gain 33.8 / 73.4, max-probability 30.6 / 72.1. Table 3 AmbiQT top-1 EM column / table / join / precomputed aggregate: 58.95 / 57.81 / 86.88 / 75.24 (best baseline 48.06 / 41.99 / 78.82 / 68.32). Table 4 Spider 2.0: DIN-SQL 1.46 -> 4.41, Spider-Agent 13.71 -> 17.12, LinkAlign 24.86 -> 27.91.
- Internal inconsistencies (text vs Table 1; "top-11" caption) and the backbone used for the results is not stated. Code: placeholder link only. Reimplementation: moderate, but numbers are not reproducible as stated.

**10. PlanPool: "Beyond Correctness: Resolving Underspecification in Agentic Text-to-SQL"** (Wen-Zhi Li, Yue Gong, Konstantinos Kanellis, Balakrishnan Murali Narayanaswamy; arXiv 2610.02739). [NOTES] — [arXiv HTML](https://arxiv.org/html/2610.02739v1)
- Agent keeps its clarification plan as a mutable pool. Claude-Opus-4.8 backbone. Ambiguity recall / execution accuracy / silent-failure %: BIRD-Lite (171 tasks kept of 300) 87.5 / 81.3 / 8.2; BIRD-Full (225 of 600) 84.6 / 67.1 / 8.4; Spider multi-ambiguity (297, built by extending PRACTIQ's corruption operators) 94.3 / 76.1 / 4.0. Baselines: Plan-Prompt 80.8 / 79.5 / 10.5 (Lite), naive ReAct 73.9 / 74.3 / 17.0 (Lite). Cost $0.32 / $0.30 / $0.07 per query. No code link.

**11. Bridge: "Bridge: Database-Grounded Interactive Disambiguation for Text-to-SQL"**, Sau Lai Yip, Yue Pang, Shiwen Wu, Xiaofang Zhou (HKUST). arXiv 2611.17770v1, 13 Nov 2026, PVLDB template, no confirmed venue. [PART] — [arXiv HTML](https://arxiv.org/html/2611.17770)
- Offline: Column Ambiguity Graph (candidate column pairs from embedding / name / value-overlap signals, each verified by one LLM call) + value LSH index. Online: parse the rejected seed SQL (no LLM), graph lookup + value retrieval (no LLM), then 1 detection call (question, seed SQL, schema subset, retrieved entries) that emits a batch of clarification questions (2.33 per case at turn 1), user answers, SQL regeneration; later turns use Sphinteract's SRA restricted to AmbOutput and AmbQuestion.
- Backbones: offline qwen3.7-plus; online Qwen3.5-27B; seed parser Qwen3-Coder-30B-A3B.
- Data: all 1,534 BIRD-dev questions, no evidence; the seed SQL is wrong on 732. Simulated user (Qwen3.5-27B with gold SQL).
- Results (EX_col; tokens per case): Bridge turn 4 77.38 (9.78K), turn 1 70.66; Sphinteract turn 4 65.78 (10.20K), turn 10 69.82; AmbiSQL 63.49 (20.27K); AtomSQL 55.67; CLEAR 52.87 (CLEAR flagged ambiguity in only 84 of 1,534 cases).
- Code: https://github.com/slyipae1/BRIDGE exists (98 files incl. offline prompts and `eval/evaluate_EX_col.py`); licence: none detected.

**12. ARCS: "ARCS: Towards Precise Text-to-SQL via Structured Disambiguation"**, Yihao Hu, Yanlin Feng, Naoki Otani, Nikita Bhutani (Megagon Labs). arXiv 2610.09396v2, no venue. [PART; appendix D.1 with the pipeline detail unread] — [arXiv HTML](https://arxiv.org/html/2610.09396)
- Benchmark + interaction format rather than a detector: 311 task instances (one place says 331) from 101 questions, 413 SQLs, five BIRD databases + one Spider 2.0; all questions are ambiguous. System: ReAct agent with a `get_schema` tool lists ambiguity points, split into finite (enumerate options) and infinite (numeric threshold with a parameter); user answers by multiple choice / slider; parameterised SQL is generated.
- 23 backbones. Table 1: best end-to-end execution accuracy gpt-5 (medium) 57.88; gpt-6-sol 51.77; gpt-4.1 29.90; best open model gptoss-120b 26.05. Full recall of ambiguity points: gpt-5 (high) 61.09; perfect disambiguation: no model above 14% (gemini-3-pro 13.83). Figure 5 (o4-mini): structured 42.44 EX at user effort 18 vs unstructured interpretation generation 28.94 at effort 39 vs free conversation 43.73 at effort 34.
- Code/data: project page megagonlabs.github.io/tabulaflow/research/arcs/; repository https://github.com/megagonlabs/tabulaflow exists (non-standard licence). Whether ARCS data is inside it was not checked.

**13. BIRD-Interact baseline agents** ("BIRD-INTERACT: Re-imagining Text-to-SQL Evaluation for Large Language Models via Lens of Dynamic Interactions", Nan Huo, Xiaohan Xu, Jinyang Li, ..., Reynold Cheng; arXiv 2510.05318v3; ICLR 2026 per the earlier notes). [PART] — [arXiv HTML](https://arxiv.org/html/2510.05318v3)
- 300 (Lite) + 600 (Full) tasks; ambiguities per task 5.16 (Lite) and 3.89 (Full); every task starts with an ambiguous sub-task (no clear questions).
- c-Interact: system gets the sub-task, database metadata and knowledge base, may ask up to (number of ambiguities + patience 3) clarifications, then writes SQL; one debugging retry. a-Interact: ReAct agent with 9 actions (ask user, query DB, read schema / knowledge, submit...), budget 6 + 2 x ambiguities + 2 x patience.
- Table 2 (Full; c-Interact phase-1 / end-to-end / reward; a-Interact the same): GPT-5 14.50 / 8.67 / 12.58 and 29.17 / 17.00 / 25.52; Gemini-2.5-Pro 25.00 / 16.33 / 20.92 and 20.33 / 10.33 / 17.33; Claude-Sonnet-4 22.33 / 14.17 / 18.35 and 27.83 / 12.67 / 23.28.
- Code: https://github.com/bird-bench/BIRD-Interact exists, MIT, 1,028 stars, last push 2026-12-06.

**14. PASCAL: "When the Bottleneck Shifts: Diagnosing and Closing Information Gaps in Interactive Text-to-SQL"**, Mengyi Yan, Zhinian Ma, Yue Wang, Yaoshu Wang, Xiaoke Zhu, Zizhe Wang, Haoyi Zhou, Zhumin Chen. EMNLP 2026 main, pp. 10655-10687. [ABS] — [ACL Anthology](https://aclanthology.org/2026.emnlp-main.465/)
- Training-free agent layer that orders information-acquisition actions (schema, knowledge base, user) by cost-normalised priority before SQL generation. Abstract: 51.0% phase-1 and 37.0% two-phase success on BIRD-Interact with a local 35B backbone, up to 14.7 points above leaderboard frontier models. No code link on the page. An information-acquisition agent, not an ambiguity detector.

**15. PRACTIQ classification baseline** ("PRACTIQ: A Practical Conversational Text-to-SQL dataset with Ambiguous and Unanswerable Queries", Mingwen Dong et al., Amazon; arXiv 2410.11076; NAACL 2025 long.13 per the Anthology listing). [FULL arXiv v1] — [arXiv HTML](https://arxiv.org/html/2410.11076v1), [ACL](https://aclanthology.org/2025.naacl-long.13)
- One few-shot call (0-3 demonstrations per category, each with step-by-step reasoning) that assigns one of 9 categories: 4 ambiguous (SELECT column 171, WHERE column 105, values within column 122, filter criteria 303), 4 unanswerable (943 in total), answerable (1,034 Spider dev questions). Context: schema in markdown with sample values + cell values retrieved by fuzzy match (or oracle cell values).
- Backbones: Claude 3.5 Sonnet, Claude 3 Sonnet / Haiku, Mixtral-large-v2, Mixtral-8x7b, Llama-3.1 70B.
- Numbers (Section 5): Claude 3.5 Sonnet 9-way accuracy 77.4% with oracle cell values (75.9% excluding answerable), 74.3% without (72.4%); most other models below 60%; humans 88.33% 9-way and 93.75% binary. No per-category LLM table.
- Code: paper has a placeholder link; https://github.com/amazon-science/conversational-ambiguous-unanswerable-text2sql exists (non-standard licence, last push 2026-04-21); its contents were not opened.

**16. CLARITY's baselines** (Sarwar et al., Oracle; ACL 2026 Industry, arXiv 2604.22313). [NOTES] — [arXiv HTML](https://arxiv.org/html/2604.22313)
- The only detection baseline is AmbiSQL (plus a variant AmbiSQL-CT). Detection accuracy (DA) / match accuracy (MA, the right schema element): Spider column uni-facet 99.6 / 57.8, multi-facet 100.0 / 20.4; BIRD column 98.9 / 50.1 and 100.0 / 5.4; Spider value 98.0 / 22.0 and 96.8 / 35.1; BIRD value 98.8 / 37.7 and 98.0 / 26.0. Evaluated on ambiguous instances only.

**17. ABISS agent protocol** ("ABISS: Evaluating Text-to-SQL Systems Through Agent Interaction", Giovanni Sullutrone, Luca Sala, Sania Aftar, Georgia Koutrika, Sonia Bergamaschi; arXiv 2607.23340v2). [PART; 160k chars unread] — [arXiv HTML](https://arxiv.org/html/2607.23340)
- Optional classification call (13 subcategories incl. 2 answerable ones), then up to 3 clarification turns + 1 final turn; each turn the model writes SQL, asks, or gives feedback. ABISS-BIRD 2,871 and ABISS-Spider 2,984 questions; answerable questions are 9.4% / 9.2%. Ten models (7B-125B open models + Claude Haiku 5.5). Table 1 recognition rate in "Predicted" mode: Claude Haiku 5.5 79.0 (BIRD) / 83.3 (Spider); Qwen2.5-7B 51.6 (BIRD). Section 6.3: when the classifier calls an ambiguous question answerable, the model asks in only 0.8% (Qwen3.8-Flash) / 3.0% (Haiku 5.5) of cases.
- Code: https://github.com/giosullutrone/ABISS-Evaluating-Text-to-SQL-Systems-Through-Agent-Interaction exists, MIT.

**Other items seen.**
- MAIC-TQA ("ODUTQA-MDC: A Task for Open-Domain Underspecified Tabular QA with Multi-turn Dialogue-based Clarification", ACL 2026 long.499, arXiv 2604.10159): BERT intent classifier + three prompted agents; detection of the WHERE-level gap is triggered by empty execution results; Chinese domain data (209 tables, 25,105 QA pairs; 5,095 well-specified); Pass@1 e.g. Qwen3 32B 24.20 -> 57.89. Not model-agnostic end to end (trained BERT), different benchmark. [FULL] — [arXiv HTML](https://arxiv.org/html/2604.10159v1)
- PRECISE-LLM (Zenodo 21938237): rule-based detector, no LLM in detection; AMBROSIA detection F1 0.657 held-out. Not an LLM pipeline. [NOTES] — [Zenodo](https://zenodo.org/records/21938237)
- CLUES, "Disentangling Ambiguity from Instability in Large Language Models: A Clinical Text-to-SQL Case Study" (arXiv 2602.12015): models text-to-SQL as interpretations then answers to separate ambiguity from instability; clinical data. Search snippet only, UNVERIFIED. — [arXiv](https://arxiv.org/html/2602.12015v1)
- "Evaluating LLMs on Conversational Text-to-SQL under Chain Ambiguity and Intent Drift" (arXiv 2608.29543) and TACO (arXiv 2606.14201): seen in search results only, UNVERIFIED. — [arXiv](https://arxiv.org/pdf/2608.29543), [arXiv](https://arxiv.org/pdf/2606.14201)

### Inferences
- "ClarifyGPT-style sampling disagreement adapted to SQL" exists under other names: Two Surfaces Mcs-10 (10 samples + AST clustering), DisGuAD (8 contrastive SQLs + component diff), EIG (candidate distribution + decision variables), AIR step 4 (execution difference). No paper named as a ClarifyGPT port was found.
- AIR, Two Surfaces and DisGuAD are the three genuinely new (H2 2026) training-free detectors; each uses a different benchmark, so none has been compared with the others.

### Gaps
- PASCAL full text, PlanPool/CLARITY/IntentRL/Disambiguate-First (taken from earlier notes) were not re-opened here.
- AIR Synthesizer prompt and few-shot texts, SpecBridge Decide-then-answer prompt, ARCS Appendix D.1, DisGuAD feature weights: not seen.
- No NeurIPS 2026 or SIGMOD/VLDB 2027 research-track pipeline on this topic was found by search (absence of evidence from four searches).

## Q2. What is the detection decision, and can it be converted to a question-level "ambiguous / clear" flag?

### Takeaway
No pipeline outputs a calibrated binary flag as its primary result. The usable conversions are: number of execution-distinct interpretations > 1 (AIR, Disambiguate-First, IntentPrompt, SpecBridge, Two Surfaces on AMBROSIA), non-empty list of flagged phrases / clarification questions (AmbiSQL, Si-1, Sphinteract early stop, DisGuAD), and predicted category != answerable (PRACTIQ, ABISS). Several pipelines are close to always-positive under that conversion.

### Cited Findings
| Method | Native decision | Flag conversion | Caveat |
|---|---|---|---|
| AIR | set of interpretations after execution pruning (1..5) + clarification text; Anchor confidence >= 0.95 skips the Adversary | ambiguous iff more than one interpretation survives | Has two tunable thresholds (0.95, 0.5), so a score exists. — [AIR](https://arxiv.org/html/2610.24248v1) |
| Two Surfaces Si-1 / Mcs-1 | numbered list of clarification questions | ambiguous iff list non-empty | Mcs-1 emits at least one question on 98.8-100% of tasks (Table 2), and 4-9 questions per sample; as a flag it is near-constant. — [PDF](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf) |
| Two Surfaces on AMBROSIA | one SQL per distinct execution result | more than one distinct result | Average unique SQLs 2.3 (Si-1) to 6.9 (union) — same source |
| AmbiSQL | list of ambiguous phrases with type labels + multiple-choice questions | ambiguous iff list non-empty | Loop ends "until no ambiguity remains", so an empty list is a defined output. — [v2](https://arxiv.org/html/2508.15276v2) |
| Sphinteract | asks after the user rejects the SQL; CQs & ES may stop | "stop at round 1" = clear | Needs the rejection signal; without it the conversion is not what the paper evaluates. — [PDF](https://www.vldb.org/pvldb/vol18/p1145-zhao.pdf) |
| DisGuAD | argmax over askable targets, one question per turn | ambiguous iff any eligible target; or use the disagreement vote counts as a score | "no separate binary ambiguity classifier or threshold" in the paper. — [DisGuAD](https://arxiv.org/html/2611.21645) |
| SpecBridge Decide-then-answer | explicit open / not-open decision, then one SQL per reading | direct | The only prompt pipeline with an explicit decide step evaluated on clear requests. — [SpecBridge](https://arxiv.org/html/2611.04318) |
| Disambiguate-First / IntentPrompt | list of interpretations, executed and de-duplicated | more than one distinct result | Disambiguate-First "does not explicitly classify" [NOTES]. — [DFPL](https://arxiv.org/html/2502.18448v2) |
| EIG | decision variables among candidate SQLs | any divergent variable / top confidence below threshold | Threshold value not given. — [EIG](https://arxiv.org/html/2507.06467) |
| PRACTIQ, ABISS | category label | label != answerable | 9-way / 13-way; binary derivable. — [PRACTIQ](https://arxiv.org/html/2410.11076v1), [ABISS](https://arxiv.org/html/2607.23340) |
| BIRD-Interact agents, PlanPool, PASCAL, ARCS | ask action(s) | asked at least once | Benchmarks contain no clear tasks, so the flag is never tested. — [BIRD-Interact](https://arxiv.org/html/2510.05318v3) |

### Inferences
- For a common table, the cleanest uniform rule is "number of execution-distinct interpretations > 1" for the enumerating pipelines and "non-empty output list" for the introspective ones; the rule must be stated per baseline because the papers do not define it.
- Two Surfaces detectors and BIRD-Interact agents were built for always-ambiguous inputs; expect very high false-alarm rates if run unchanged on clear questions (Mcs-1's 98.8-100% is direct evidence).

### Gaps
- None of the papers publishes per-question output counts on the clear subset except AIR's aggregate (Q3), so flag-level precision cannot be derived from published numbers.

## Q3. Which report results on clear (unambiguous) questions: false-alarm rate or binary F1?

### Takeaway
None of the pipelines reports a binary ambiguous-vs-clear F1 or AUROC. The published evidence about clear questions is indirect: AIR's "queries with extra outputs" on the mixed AMBROSIA test, IntentPrompt's metrics on the 309 unambiguous questions, SpecBridge's false alarms on specific requests, PRACTIQ's 9-way accuracy with and without the answerable class, and ABISS counting feedback on answerable questions as a failure.

### Cited Findings
- AIR: metrics are over the whole 440-question AMBROSIA test (131 ambiguous + 309 unambiguous); results on the 309 alone are not given; no false-alarm metric. Proxy: "queries with extra outputs" 145 (33.0%) for AIR vs 336 (76.4%) for IntentRL (Table 2, full DB); perfect match 46.4-49.1% vs 20.2-23.2% (Table 3). — [AIR](https://arxiv.org/html/2610.24248v1)
- IntentPrompt / IntentRL: separate rows for the 309 unambiguous questions: 235B Instruct recall 74.1 / precision 57.8; IntentRL 88.7 / 74.7; SFT 77.7 / 74.7 [NOTES]. Precision below 100 on clear questions means extra outputs, but it is interpretation-level, not a flag rate. — [IntentRL](https://arxiv.org/html/2511.10453v4)
- SpecBridge: on specific (clear) requests, "at most one of 204 responses per model called the choice open"; alternatives on other choices in 4-20 of 204 responses; Decide-then-answer precision change -0.3 ± 3.7 on AMBROSIA (60 unambiguous of 150 per model). — [SpecBridge](https://arxiv.org/html/2611.04318)
- PRACTIQ: answerable is one of 9 classes (1,034 of 2,812); Claude 3.5 Sonnet 74.3% overall vs 72.4% excluding answerable; no confusion matrix for LLMs in the text. — [PRACTIQ](https://arxiv.org/html/2410.11076v1)
- ABISS: answerable questions (9.4% / 9.2%) included; feedback on them counts as failure; no false-alarm rate reported in the part read. — [ABISS](https://arxiv.org/html/2607.23340)
- AMBROSIA paper side result: Llama3-70B labels 81.2% of ambiguous and 26.1% of unambiguous questions correctly, i.e. it over-predicts ambiguity [NOTES]. — [AMBROSIA](https://arxiv.org/html/2406.19073)
- No clear questions at all: Two Surfaces on BIRD-Interact (every task ambiguous; its "precision" is the share of questions the simulator accepts) and on AMBROSIA (1,149 ambiguous only); AmbiSQL (40 ambiguous queries; its 87.2% precision is over detected ambiguity items); CLARITY (DA on ambiguous instances only, so DA is recall) [NOTES]; DisGuAD, PlanPool, ARCS, BIRD-Interact agents. — [Two Surfaces](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf), [AmbiSQL v1](https://arxiv.org/html/2508.15276v1), [DisGuAD](https://arxiv.org/html/2611.21645), [ARCS](https://arxiv.org/html/2610.09396)
- Bridge evaluates all 1,534 BIRD-dev questions (802 with a correct seed SQL) but reports no over-asking number; CLEAR flagged ambiguity in 84 of 1,534. — [Bridge](https://arxiv.org/html/2611.17770)
- A 2026 "rule-gated 7B analytics agent" preprint (arXiv 2608.09254) is reported by a search summary to count 4 over-clarifications and 12 over-abstentions and to find near-zero self-judged ambiguity detection by a 7B model; not opened, UNVERIFIED. — [mirror](https://bytez.com/docs/arxiv/2608.09254/paper)

### Inferences
- A table with flag precision, recall, F1 and false-alarm rate on the 131 / 309 AMBROSIA test would be the first of its kind; every LLM-pipeline number in it has to be produced by re-running, not copied.
- AIR is the only training-free pipeline whose published protocol already contains the clear questions of AMBROSIA, which makes it the least arguable baseline to re-run for a binary flag.

### Gaps
- Whether the unread parts of SpecBridge (59k chars), ABISS (160k) or BIRD-Interact (88k) contain a confusion matrix was not checked.

## Q4. Public code and prompts

### Takeaway
Seven pipelines have a working repository; AIR, DisGuAD, PlanPool, EIG and PASCAL do not, but AIR and DisGuAD print their prompts in the appendix.

### Cited Findings
| Method | Repository (checked 2026-12-11) | Licence (GitHub API) | Prompts public | Reimplementation from paper alone |
|---|---|---|---|---|
| AIR | none stated | - | Anchor, Adversary, SQL agents in Appendix A; Synthesizer missing | moderate |
| Two Surfaces | [BHT-Math/text2sql-ambiguity-detection](https://github.com/BHT-Math/text2sql-ambiguity-detection) | none detected (README said Apache-2.0 per earlier notes) | yes, in code | easy |
| AmbiSQL | [JustinzjDing/AmbiSQL](https://github.com/JustinzjDing/AmbiSQL) | Apache-2.0 | yes (`ambisql/prompts/`) | easy with repo, hard from the demo paper |
| Sphinteract | [ZhaoFuheng/Sphinteract](https://github.com/ZhaoFuheng/Sphinteract) | MIT | yes (notebooks + logged prompts) | easy |
| DisGuAD | none | - | Appendix C | moderate (feature weights missing) |
| SpecBridge | [Xyc-arch/specbridge-artifact](https://github.com/Xyc-arch/specbridge-artifact) | MIT | generator, request sets, responses, scoring | easy |
| Disambiguate-First | [saparina/disambiguate-then-parse](https://github.com/saparina/disambiguate-then-parse) | MIT | yes | needs the LoRA infilling model |
| IntentRL / IntentPrompt | [saparina/intentRL](https://github.com/saparina/intentRL) | none detected | yes | easy for the prompt baseline |
| Bridge | [slyipae1/BRIDGE](https://github.com/slyipae1/BRIDGE) | none detected | offline prompts and eval script | moderate |
| BIRD-Interact agents | [bird-bench/BIRD-Interact](https://github.com/bird-bench/BIRD-Interact) | MIT | yes | easy |
| ABISS | [giosullutrone/ABISS-...](https://github.com/giosullutrone/ABISS-Evaluating-Text-to-SQL-Systems-Through-Agent-Interaction) | MIT | yes | easy |
| PRACTIQ | [amazon-science/conversational-ambiguous-unanswerable-text2sql](https://github.com/amazon-science/conversational-ambiguous-unanswerable-text2sql) | non-standard | contents not opened | moderate |
| ARCS | [megagonlabs/tabulaflow](https://github.com/megagonlabs/tabulaflow) (project repo) | non-standard | not checked | moderate |
| EIG | placeholder link | - | no | numbers not reproducible |
| PlanPool, PASCAL | none found | - | not checked | hard |
| Benchmarks | [saparina/AMBROSIA](https://github.com/saparina/AMBROSIA) (none detected), [testzer0/AmbiQT](https://github.com/testzer0/AmbiQT) (MIT) | | | |

### Gaps
- Repository contents were only listed, not run. PRACTIQ and tabulaflow contents were not inspected.

## Q5. Which one or two are the strongest and most standard baselines today?

### Takeaway
For a detector evaluated on AMBROSIA / AmbiQT with a binary flag, the two baselines a reviewer will expect are (1) AIR, the only 2026 training-free multi-step pipeline with strong numbers on both benchmarks and on the mixed ambiguous + clear test, and (2) a taxonomy-prompted single-call introspective detector, for which AmbiSQL is the standard citation (CLARITY, Bridge and Two Surfaces all use or position against it). A sampling-disagreement baseline (Two Surfaces Mcs-10 / union) is the natural third.

### Cited Findings
- AIR beats the RL-trained IntentRL in the schema-only setting on AMBROSIA (F1 .679 vs .618) and on AmbiQT F1 in both settings (.686 vs .594; .675 vs .570), but loses with full DB on AMBROSIA (.729 vs .786) and on AmbiQT All-Found (.439 vs .525). — [AIR](https://arxiv.org/html/2610.24248v1)
- AmbiSQL is the detection baseline in CLARITY (ACL 2026 Industry) and a main baseline in Bridge; Two Surfaces calls it "the closest introspective baseline" but does not run it because it uses a predefined taxonomy and exemplars. Its own evaluation is 40 queries. — [CLARITY](https://arxiv.org/html/2604.22313), [Bridge](https://arxiv.org/html/2611.17770), [Two Surfaces](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf)
- Sphinteract is the standard interactive-resolution baseline (PVLDB 2025; re-run by Bridge), but it is triggered by SQL rejection, not by detection. — [Sphinteract](https://www.vldb.org/pvldb/vol18/p1145-zhao.pdf)
- Two Surfaces is the only paper that compares introspection and SQL sampling on the same questions, with call and token budgets (Si-1: 1 call, 9.7k input tokens; union: 3 calls, 20.3k; Mcs-10: 11 calls, 98.8k), and has code. Its AMBROSIA AllFound is low (13.4 at best with Qwen3.5-122B, all-ambiguous 1,149 set). — [Two Surfaces](https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/AIDB/aidb26_10.pdf)
- Prompted single-call baselines already have reference numbers on the 131 / 309 split: Sonnet 4.5 prompt baseline (AIR Table 1: F1 .610 full DB, .548 schema-only) and IntentPrompt with Qwen3-235B (ambiguous full coverage 18.3) [NOTES]. — [AIR](https://arxiv.org/html/2610.24248v1), [IntentRL](https://arxiv.org/html/2511.10453v4)

### Inferences
- Recommended baseline set, in order of reviewer weight: (a) AIR re-implemented from its appendix prompts, both context settings, flag = more than one surviving interpretation; (b) AmbiSQL detection prompt from its repository, flag = non-empty list; (c) Two Surfaces Si-1 and Mcs-10 / union from its repository; (d) single-call prompt baseline (IntentPrompt or the AIR "Prompt baseline") on the same backbone; (e) IntentRL-4B as the trained reference. All on the same backbone(s), with calls and tokens per question reported.
- Risks to state openly: AIR has no released code and uses AMBROSIA few-shot examples (in-distribution for AMBROSIA, out-of-distribution for AmbiQT); AmbiSQL's taxonomy targets BIRD-style schema/value ambiguity and LLM-knowledge ambiguity, not scope/attachment; Two Surfaces detectors nearly always emit questions.
- On BIRD-Interact the standard baselines are the released ReAct a-Interact agent and the original c-Interact policy; DisGuAD (c-Interact) and Two Surfaces (a-Interact) are the detection-focused add-ons, PlanPool and PASCAL the agent-level ones. These use different subsets and protocols and cannot be put in one column.

### Gaps
- No paper compares AIR, AmbiSQL, Two Surfaces and DisGuAD with each other; "strongest" is therefore a judgement from separate tables, not a measured ranking.
- Peer-review status: AIR, DisGuAD, SpecBridge, Bridge, ARCS, PlanPool and EIG are arXiv-only as of the pages read; Two Surfaces is a workshop paper; AmbiSQL is a demo paper. Peer-reviewed full papers in this list: Sphinteract (PVLDB), Disambiguate-First (Findings of ACL 2025), PRACTIQ (NAACL 2025), CLARITY (ACL 2026 Industry), PASCAL (EMNLP 2026), BIRD-Interact (ICLR 2026 per earlier notes).
