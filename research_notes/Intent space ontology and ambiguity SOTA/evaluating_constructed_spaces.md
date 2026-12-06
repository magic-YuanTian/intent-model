# Evaluating an automatically constructed category inventory (intent space / exclusive groups) without a complete gold standard

Evidence status: facts come from web search snippets, not full-paper reads, except where marked "(memory, unverified)". Items under Inferences are my own proposals.

## 1. Ontology evaluation frameworks and LLM-era updates

### Takeaway
The classic taxonomy of evaluation approaches (Brank et al. 2005) is gold standard, application-based, data-driven and criteria-based. A constructed space with no full gold can use the last three, plus a partial gold used for recall only. LLM-era ontology learning (LLMs4OL, OLLM, SCOPE/SCION) scores against a gold graph with F1-style metrics, and the newest work adds literal, fuzzy, continuous and graph variants. Every one of these needs a gold graph. None gives a recipe for gold-free validity.

### Cited Findings
- Brank, Grobelnik and Mladenić (SiKDD 2005, pp. 166–169) group evaluation into four approaches: golden standard, application-based, data-driven and assessment by humans against criteria. — [Brank survey PDF](https://aile3.ijs.si/dunja/SiKDD2005/Papers/BrankEvaluationSiKDD2005.pdf)
- Raad and Cruz (2015) use the same four-way split under different names: gold standard, corpus-based, task-based, criteria-based. — [SciTePress](https://www.scitepress.org/Papers/2015/55910/)
- OntoClean (Guarino and Welty, CACM 45(2):61–65, 2002; Handbook on Ontologies 2004) is a criteria-based method that checks ontological decisions, mainly subsumption, using meta-properties such as rigidity, identity and unity. The search did not return the meta-property details; this is from memory, unverified. — [Brank survey, which cites it](https://aile3.ijs.si/dunja/SiKDD2005/Papers/BrankEvaluationSiKDD2005.pdf)
- OOPS! (Poveda-Villalón et al., IJSWIS 2014) is an online scanner that works from the OWL source alone. Its catalogue has 41 pitfalls. A 2016 thesis reports 48 methods covering 33 of the 41. — [UPM OOPS!](https://www.upm.es/recursosidi/en/offers-resources/technological-solutions/oops-ontology-pitfall-scanner-4), [thesis](https://tesis.biblioteca.upm.es/tesis/8205)
- OOPS!+ is an LLM-augmented extension of OOPS!. One listing gives ISWC 2026, which is unverified. — [CEUR Vol-4348 paper83](https://ceur-ws.org/Vol-4348/paper83.pdf)
- OntoQA (Tartir et al., 2005) is a metric suite over ontology schema and population. — [OntoQA](https://scholarcommons.sc.edu/aii_fac_pub/294) Its specific metrics (relationship richness, inheritance richness, attribute richness, class richness and so on) are from memory, unverified.
- LLMs4OL 2024 (1st challenge, Babaei Giglou, D'Souza, Auer). There are three tasks: term typing (A), taxonomy discovery (B) and non-taxonomic relation extraction (C). It has 21 subtasks and data from WordNet, GeoNames and UMLS. It scores with precision, recall and F1 on Codalab, in few-shot and zero-shot phases. 14 teams entered and 8 reached the final leaderboard. — [arXiv 2409.10146](https://arxiv.org/abs/2409.10146)
- OLLM (Lo, Jiang, Li, Jamnik, NeurIPS 2024) learns a taxonomic backbone end to end from Wikipedia categorisation metadata, with a regulariser against overfitting to frequent concepts. It proposes new graph-similarity metrics instead of plain edge F1, and the slides list "Literal F1" and "Motif Distance". — [arXiv 2410.23584](https://arxiv.org/abs/2410.23584), [NeurIPS poster](https://neurips.cc/virtual/2024/poster/94942)
- SCOPE and SCION (ICML 2026; arXiv 2607.21610) is a benchmark and reference pipeline for schema induction and fusion from text. It uses 24 public IE sources with evaluation-only gold schema graphs. SCION restricts naming, merging and filtering. It is scored with Literal, Fuzzy, Continuous and Graph metrics. — [ICML page](https://icml.cc/virtual/2026/poster/64881), [arXiv](https://arxiv.org/pdf/2607.21610)
- EDC (Extract, Define, Canonicalize, EMNLP 2024) has a canonicalization phase aimed at semantically equivalent relations that coexist un-unified. — [arXiv 2404.03868](https://arxiv.org/pdf/2404.03868.pdf)
- A CEUR paper evaluates open-schema extraction without gold annotations. It uses agreement across LLM outputs plus field-name diversity and cardinality. — [CEUR Vol-4291 paper5](https://ceur-ws.org/Vol-4291/paper5.pdf)
- OntoLearner is a modular library for ontology learning with LLMs. — [arXiv 2607.01977](https://arxiv.org/pdf/2607.01977)

### Inferences
- The "four approaches" map onto a paper structure.
  - Application-based: does the space improve downstream ambiguity detection or disambiguation?
  - Data-driven: does the space cover what actually varies in the database content?
  - Criteria-based: OOPS!-style pitfall checks adapted to exclusive groups.
  - Gold: only a small hand-built partial gold, used for recall.
- The F1 variants in OLLM and SCOPE are matching functions. Literal means exact string match, fuzzy uses edit or embedding thresholds, and continuous uses soft similarity scores. They can be reused to match a constructed group set against a partial gold or against another run.
- OOPS!-style pitfalls adapt directly to exclusive groups. Examples are an empty or one-member group, duplicate readings in one group, two groups with the same decision point, an unlabeled reading, and a group whose readings are not mutually exclusive.

### Gaps
- I did not verify the exact OntoQA metric definitions, the OntoClean meta-property rules, or the continuous and fuzzy F1 formulas in OLLM and SCOPE. Read the papers before citing formulas.
- I found no LLMs4OL 2025 overview or its metric changes.
- I found no competency-question evaluation source in these searches. It is standard (Grüninger and Fox 1995), but I did not source it here.

## 2. Coverage without a full gold standard (pooling, capture–recapture, saturation)

### Takeaway
Pooling gives a relative recall bound, and its known bias is against systems that did not contribute to the pool. Capture–recapture and species-richness estimators (Chao1, Lincoln–Petersen, jackknife) estimate how many items all runs or methods miss. They have been used for software inspection defects and for LLM knowledge omission. The key risk is violated assumptions: heterogeneous detectability makes the estimate a lower bound, and a source that adds a burst of items can inflate it.

### Cited Findings
- Zobel (SIGIR 1998) found TREC rankings reliable, because pooling bias did not significantly change relative system measurements. Recall is overestimated because many relevant documents go unfound. — [Zobel SIGIR 98](https://people.eng.unimelb.edu.au/ammoffat/sigir98/abstracts/zobel.html)
- Büttcher, Clarke, Yeung and Soboroff (SIGIR 2007): pooled evaluation is biased against systems that did not contribute to the pool. They propose building an unbiased judgment set from the original judgments. — [NIST listing](https://www.nist.gov/publications/reliable-information-retrieval-evaluation-incomplete-and-biased-judgements)
- Buckley, Dimmick, Soboroff and Voorhees (2007): TREC 2005 pools favor relevant documents containing topic title words. — [Springer, doi 10.1007/s10791-007-9032-x](https://link.springer.com/doi/10.1007/s10791-007-9032-x)
- Lu, Moffat and Culpepper (IRJ 2016): on large collections, recall-based metrics should not be the sole basis for comparing systems. — [Moffat abstract](https://people.eng.unimelb.edu.au/ammoffat/abstracts/lmc16irj.pdf)
- Capture–recapture in software inspections was introduced in 1992 to estimate remaining faults. The Petersson, Thelin, Runeson and Wohlin review (JSS 2004) covers 10 years of work and proposes inspection decision points based on the estimates. — [Lund record](https://lup.lub.lu.se/search/publication/282e2518-f7d2-49e0-bd9c-49934bcf9849)
- Briand et al. (2000) found estimators strongly affected by the number of inspectors, and recommended a model with heterogeneous detection probabilities and its Jackknife estimator. Most studies report Mh-JK as best. — [Pure UL record](https://pure.ul.ie/en/publications/a-comprehensive-evaluation-of-capture-recapture-models-for-estima/)
- "Evaluating the Unseen Capabilities: How Many Theorems Do LLMs Know?" treats repeated LLM outputs as samples and estimates how many known items never surfaced. — [arXiv 2506.02058](https://arxiv.org/html/2506.02058v1)
- A Towards Data Science post applies capture-recapture to LLM agents reviewing contracts. Agents found about 75% of clauses, and the estimate can run high when sources find different kinds of item. This is a blog, so treat the numbers as indicative. — [TDS](https://towardsdatascience.com/how-to-estimate-the-recall-of-ai-agents-with-capture-recapture/)
- A survey of KB completeness warns that classical recall estimators overestimate the population when one contributor adds many entities at once. — [arXiv 2305.05403](https://arxiv.org/pdf/2305.05403)
- Chao's estimator is covered by Chao (2017), "Estimating the population size for capture-recapture data with unequal catchability" and later reviews. — [Chao 2017 PDF](https://gwern.net/doc/statistics/order/capture/2017-chao.pdf)
- Formulas from memory, unverified:
  - Chao1 = S_obs + f1² / (2 f2), where f1 is the number of items seen in exactly one run and f2 the number seen in exactly two.
  - The bias-corrected form is S_obs + f1(f1−1) / (2(f2+1)).
  - Lincoln–Petersen N = n1 n2 / m, where m is the overlap between two independent samples.
  - Chao1 is a lower bound under heterogeneous detectability.

### Inferences
- Use each construction run, or each independent construction method such as schema-only, data-profiling-only and LLM-from-questions, as a "capture occasion".
  - Define the unit as a canonicalized exclusive group, or as a (decision point, reading) pair.
  - Compute f1 and f2 over the occasions and report Chao1 with a bootstrap confidence interval.
  - Report estimated coverage = S_obs / Chao1.
- Plot a saturation (accumulation) curve of distinct groups against the number of runs, with random orderings of runs.
- A flat curve and a small f1 are the evidence of near-completeness. Because runs from the same LLM are correlated, the estimate is optimistic. Prefer methods that differ in kind, and state that the estimate is a lower bound.
- Pool across methods and judge the pool blind, as in TREC. Report each method's unique contribution (leave-one-method-out recall) to quantify the pooling bias toward contributors.
- Detection heterogeneity is real here: obvious decision points will be found by every run and subtle ones by few. Use Chao1 or the jackknife, not Lincoln–Petersen.

### Gaps
- I found no paper that applies Chao1 to estimating the completeness of an LLM-built taxonomy or ambiguity inventory. I would present it as new, but I cannot rule out an existing application.
- I did not verify the formulas against a primary source.

## 3. Stability and reproducibility of LLM-generated structures

### Takeaway
Recent work already runs generation several times and reports run-to-run agreement, usually as label-agnostic structure overlap, with a consensus taxonomy built from recurring groupings. Reported numbers are scattered, and I found no standard.

### Cited Findings
- Yearsley and Kurteva, "Investigating Stability and Consensus in LLM Taxonomy Generation" (CEUR Vol-4293): LLMs from three providers, a label-agnostic stability measure that counts sibling pairs co-occurring across runs, and a conservative consensus core from groupings that recur. The richest taxonomies are not the most stable. A consensus can be recovered from several unreliable runs without a reference. The details come from a search summary, so re-read before citing. — [CEUR paper38](https://ceur-ws.org/Vol-4293/paper38.pdf)
- A 2026 study of LLM taxonomy generation in the SE domain compares TnT-LLM and CLIMB over 5 repeated generations, and reports the max-min range of alignment. CLIMB is more stable structurally. Human–LLM agreement is comparable to human–human on all 7 datasets (mean pairwise |Δ| < 0.15). — [arXiv 2608.01592](https://arxiv.org/pdf/2608.01592)
- A paper on reasoning-pattern taxonomies ran induction 5 times, and most features appeared in 4 of 5 runs. — [arXiv 2509.24147](https://arxiv.org/pdf/2509.24147)
- TIGA, a tool-grounded taxonomy-induction agent, showed higher run-to-run variability in some settings. — [arXiv 2611.13966](https://arxiv.org/pdf/2611.13966)
- Textonomy (ICNLSP 2026) frames evaluation as reproducibility (alignment with human coding) plus stability (intra-model consistency), tied to inter-rater and intra-rater reliability. — [ACL Anthology 2026.icnlsp-1.3](https://aclanthology.org/2026.icnlsp-1.3.pdf)
- TnT-LLM (Wan et al. 2024) validates each stage with deterministic metrics, human raters and a GPT-4 rater. Inter-rater reliability uses Fleiss' and Cohen's kappa, read as above 0.4 moderate and above 0.6 substantial. The classification stage compares the LLM with a human consensus label. — [arXiv 2403.12173](https://arxiv.org/html/2403.12173v1)
- TopicGPT (Pham et al., NAACL 2024) scores against human-annotated Wikipedia topics with harmonic-mean purity (0.74 vs 0.64 for the best baseline), NMI and ARI. One version reports 30.3% of topics misaligned vs 62.4% for LDA. — [arXiv 2311.01449](https://arxiv.org/abs/2311.01449v2)
- "LLM Stability: a detailed analysis with some surprises" studies output stability at fixed settings. — [arXiv 2408.04667](https://arxiv.org/html/2408.04667v2)

### Inferences
- Report for each pair of runs: set Jaccard and soft-matched set F1 (embedding or edit threshold), over groups and over readings inside matched groups.
- Report ARI or NMI over the induced partition of readings into groups, which does not depend on labels.
- Report group-level survival frequency: the share of groups appearing in at least k of R runs.
  - A group present in at least 4 of 5 runs is core, and the rest is a tail.
  - Show that the consensus core is a stable subset and that the tail is what Chao1 reasons about.
- Krippendorff's alpha applies if each (decision point, candidate group) is treated as a binary label assigned by each run. This is my proposal, not a cited use.
- Use 3 to 5 runs at nonzero temperature, with a seed-variance row for the full pipeline. Five matches the cited SE study.

### Gaps
- I did not retrieve the stability numbers from Yearsley and Kurteva, TnT-LLM's kappas or TopicGPT's ARI. Read the papers.
- I found no standard for the number of runs.

## 4. Validity by execution and programmatic checks

### Takeaway
Equivalence testing in SQL is done by distinguishing databases (test suites) or bounded verification, and mutation testing treats "no distinguishing input exists" as the equivalent-mutant case. This transfers directly to an admission test: two readings are a real ambiguity only if some database state makes them return different results. I found no paper that uses this as an admission test for ambiguity in a constructed inventory.

### Cited Findings
- Zhong, Yu and Klein (EMNLP 2020): test-suite accuracy executes queries on a distilled set of databases with high code coverage. The Spider metric has a 2.5% average (8.1% worst case) false-negative rate. They evaluated 21 models and manually checked 100 disagreements, and the new metric was always right. Test suites are released for 11 datasets. — [arXiv 2010.02840](https://arxiv.org/abs/2010.02840v1), code: github.com/ruiqi-zhong/TestSuiteEval
- Mutation definition: a mutant is equivalent if no test case separates its output from the original's. Nica and Wotawa use constraint solving to generate distinguishing test cases. — [arXiv 1207.2234](https://arxiv.org/pdf/1207.2234)
- McMinn, Wright et al. (TSE 2019) study "ineffective" mutants in relational schemas, which degrade test-suite quality estimates. Static removal is possible at the SQL-semantic level. — [White Rose](https://eprints.whiterose.ac.uk/126146/1/ineffective-mutants.pdf), [Wright 2014](https://gregorykapfhammer.netlify.app/download/research/papers/key/Wright2014-paper.pdf)
- Data generation for testing and grading SQL queries: a test suite of several datasets kills a mutant if at least one dataset kills it. — [arXiv 1411.6704](https://arxiv.org/pdf/1411.6704)
- VeriEQL (OOPSLA 2024) does SMT-based bounded equivalence of complex SQL with integrity constraints, and returns counterexample tables when queries differ. 96% of 3,619 non-equivalent benchmarks had counterexamples with fewer than 3 tuples. It supports far more of the benchmark than Cosette (0.2%) or SPES (1.2%). — [arXiv 2403.03193](https://arxiv.org/abs/2403.03193v1)
- Cosette (CIDR 2017) returns equivalent, inequivalent with counterexample, or unknown. — [CIDR paper](https://www.cidrdb.org/cidr2017/papers/p51-chu-cidr17.pdf)
- AmbiQT (Bhaskar et al., EMNLP 2023) has over 3,000 examples with two plausible SQLs each, in four ambiguity types built by changing Spider with ChatGPT's help. Column ambiguity changes the schema, not the text. It tests whether a system returns all valid readings in top-k. — [arXiv 2310.13659](https://arxiv.org/abs/2310.13659v1)
- "Disambiguate First, Parse Later" (Saparina and Lapata) uses SQL execution to validate interpretations, and filtered AmbiQT to 1.8K non-trivial examples by dropping gold queries with empty results. — [arXiv 2502.18448](https://arxiv.org/pdf/2502.18448)
- AmbiSQL: interactive ambiguity detection and resolution for text-to-SQL. — [arXiv 2508.15276](https://arxiv.org/html/2508.15276v1)

### Inferences
- Execution admission test, with the live database as the test database.
  - For each group, instantiate each reading as an executable query or filter for a sampled question.
  - Mark a group active if at least two readings return different result sets on current data. This matches the "two layers: group from schema, active by current data" memory note.
  - If all readings agree on the real data, run a search for a distinguishing database (synthetic rows, a VeriEQL or Cosette counterexample) to separate "latent" from "never differs".
  - No distinguishing database within the bound means the readings are equivalent mutants, so merge them or drop the group.
- Report rates: share of groups active on data, share latent (distinguishable on a synthetic database), share equivalent (redundant).
- Mutual exclusivity can be tested by execution too. For two readings of one group, check that the result sets are not identical, and that no single answer satisfies both as a different reading.
- Metamorphic tests: rename a column, reorder rows, or swap a value, and check the group survives. This is my proposal; I found no cited use in this setting.
- Caveats: VeriEQL and Cosette cover only part of SQL, and bounded checks do not prove equivalence.

### Gaps
- I found no work that uses execution divergence as the admission criterion for an ambiguity inventory. AmbiQT constructs two readings by design and does not test them this way. Describe the use as novel, with the hedge that my search was shallow.
- I did not find the metamorphic-testing sources.

## 5. LLM-as-judge validity and how many human labels are needed

### Takeaway
A judge can be used for validity checks if it is calibrated on a small human-labelled set and its error is corrected statistically. The reported methods are measurement-error correction (Rogan–Gladen style) and prediction-powered inference, and the estimates stay valid under distribution shift only for some methods. Known biases are position, verbosity, self-preference and style.

### Cited Findings
- Zheng et al. (NeurIPS 2023): GPT-4 reaches over 80% agreement with humans on MT-Bench and Chatbot Arena, the same level as human–human. The biases studied are position, verbosity, self-enhancement and limited reasoning. — [arXiv 2306.05685](https://arxiv.org/abs/2306.05685)
- Later work documents position, verbosity, self-preference and style bias. One 2026 preprint says style bias dominates (0.76–0.92) over position bias (at most 0.04). It is not peer reviewed. — [arXiv 2604.23178](https://arxiv.org/pdf/2604.23178)
- Chen et al. (ICML 2026), "Efficient Inference for Noisy LLM-as-a-Judge Evaluation": a unified framework for error-rate correction and calibration (PPI-style). Calibration is often, not always, more reliable for the same human budget. — [arXiv 2601.05420](https://arxiv.org/abs/2601.05420), [PMLR](https://proceedings.mlr.press/v306/chen26cq.html)
- "How to Correctly Report LLM-as-a-Judge Evaluations" argues existing methods are biased under shift between calibration and test sets, and offers an unbiased method with code. — [arXiv 2511.21140](https://arxiv.org/pdf/2511.21140v3)
- An Amazon PPI paper for Precision@K ranked three system variants with n=100 human labels and N=8,400 LLM judgments. — [arXiv 2601.20913](https://arxiv.org/pdf/2601.20913v1)
- A design has a large judge-only set plus a smaller calibration set with both labels. — [arXiv 2601.05420](https://arxiv.org/html/2601.05420v1)
- Textonomy and the SE taxonomy study report Human–LLM agreement near Human–Human agreement. — [arXiv 2608.01592](https://arxiv.org/pdf/2608.01592)

### Inferences
- Protocol: blind pooled judging, where the judge sees items from all methods and runs shuffled, without source labels, and with randomized reading order inside a group. Judge items: Is this decision point a real ambiguity? Are the readings mutually exclusive? Is this a duplicate of another group?
- Audit sample: stratify by method, by judge confidence and by execution-active status. About 100 human labels per judged question follows the Amazon example (n=100), but the right size depends on judge accuracy and the target interval width. Compute it from a pilot and do not copy 100.
- Report judge–human Cohen's kappa on the audit set, the PPI-corrected rate with its confidence interval, and a position-swap flip rate.
- Use a judge from a different model family than the generator, to limit self-preference.
- Execution evidence reduces the need for judges, because it is a programmatic label. Use the judge only for the validity of readings that execution cannot decide.

### Gaps
- I did not read the PPI papers' sample-size formulas or the original PPI paper (Angelopoulos et al., Science 2023, from memory, unverified).
- I did not verify the exact human-label budgets these papers recommend.

## 6. Mutual exclusivity, orthogonality and redundancy

### Takeaway
I found no source defining a standard MECE test for LLM-built category systems. The usable pieces are canonicalization and merging steps in schema-induction pipelines (EDC, SCION), unit-level duplicate checks, and execution-based equivalence.

### Cited Findings
- EDC's canonicalization phase merges semantically equivalent relations that coexist un-unified. — [arXiv 2404.03868](https://arxiv.org/pdf/2404.03868.pdf)
- SCION restricts naming, merging and filtering, and is scored with Literal, Fuzzy, Continuous and Graph metrics. — [arXiv 2607.21610](https://arxiv.org/pdf/2607.21610)
- Zero-shot open-schema entity structure discovery (Zoes) uses enrichment, refinement and unification, and notes LLMs miss rare fine-grained facts. — [arXiv 2506.04458](https://arxiv.org/html/2506.04458v2)
- OOPS! includes pitfalls about duplicate and inconsistent modelling, and Brank et al. list criteria-based assessment as an approach. — [OOPS!](https://www.upm.es/recursosidi/en/offers-resources/technological-solutions/oops-ontology-pitfall-scanner-4), [Brank](https://aile3.ijs.si/dunja/SiKDD2005/Papers/BrankEvaluationSiKDD2005.pdf)
- The OLLM and SCOPE metric families compare graph structure with soft matching. — [OLLM](https://arxiv.org/abs/2410.23584), [SCOPE](https://arxiv.org/pdf/2607.21610)

### Inferences
- Redundancy across groups: embed each group (decision point text plus readings), cluster at several thresholds, and report the duplicate rate and how it changes with the threshold. Confirm candidate duplicates by execution: if two groups produce the same partition of results over sampled questions, they are redundant.
- Exclusivity inside a group: the execution check above (distinct result sets), plus an NLI contradiction check between readings, plus blind judge audit.
- Orthogonality between groups: measure how often two groups are active on the same question, and whether one group's reading choice changes the other group's result (interaction), as a sanity check on independent selection.
- Reporting a merge rate before and after canonicalization shows the effect of the merging step.

### Gaps
- No source found for formal MECE metrics on LLM-built category systems. Both the NLI check and the interaction measure are my proposals and have no cited precedent here.

## Suggested evaluation package (inferences, summarised)
1. Validity: execution admission (active, latent, equivalent rates) plus a stratified human audit with a PPI-corrected judge estimate.
2. Coverage: a leave-one-method-out pooled recall, Chao1 coverage with a bootstrap confidence interval, and saturation curves, with a small partial gold for absolute recall.
3. Non-redundancy: duplicate rate with an embedding threshold sweep, confirmed by execution equivalence.
4. Stability: 3 to 5 runs, soft-matched Jaccard and F1, ARI over reading partitions, and a core-versus-tail survival analysis.
5. Application: effect on a downstream ambiguity detection task, as in AmbiQT-style evaluations.
