# Ontologies, knowledge graphs and semantic layers over relational databases: construction, storage, use, ambiguity

Method note: about 17 tool calls (searches plus page fetches). Items tagged [unfetched] come from search snippets only or from background knowledge (spec URLs given) and were not read in full. The CEUR join-resolution PDF could not be parsed (no pdftotext), so only its abstract-level facts are used. Several 2026 arXiv ids come from search results only. The same goes for the Schema-Refiner (anonymous, under review) and GATekeeper (student thesis) entries.

## 1. Classical database-to-ontology mapping: what it produces and how quality is evaluated

### Takeaway
Classical work yields an OWL ontology plus a declarative mapping (R2RML / D2RQ-style) from schema elements to ontology terms. It is built mostly by rules (direct mapping), with LLM variants since 2025. The only systematic benchmark found is BURR (SIGMOD 2025/26), where simple rule-based systems still beat LLM systems. None of this models ambiguity.

### Cited Findings
- W3C Direct Mapping and R2RML are the standard mapping layers. Each table becomes a class and each column a property; foreign keys become object properties. R2RML is the customizable mapping language. [unfetched, background] — [R2RML](https://www.w3.org/TR/r2rml/), [Direct Mapping](https://www.w3.org/TR/rdb-direct-mapping/)
- Ontop is the virtual-knowledge-graph/OBDA engine (SPARQL rewritten to SQL over R2RML mappings, no data copy). [unfetched, background] — [Ontop](https://ontop-vkg.org)
- BootOX (Oxford, EU Optique project, ISWC 2015) bootstraps an OWL 2 ontology and R2RML mappings from a relational DB. Its mappings follow the W3C direct-mapping guidelines, each pairing a SQL query with a class or property. It also supports complex and provenance mappings, a choice of OWL 2 profile, and alignment with existing domain ontologies. — [BootOX page](https://cs.ox.ac.uk/publications/publication9666-abstract.html), [paper PDF](https://www.cs.ox.ac.uk/files/7411/main-bootox-iswc-15.pdf)
- RIGOR (arXiv June 2025) generates OWL2-DL ontologies from relational schemas. Per table it builds a direct mapping, then enriches it by retrieving schema documentation, external domain ontologies, and the growing ontology. A Gen-LLM proposes provenance-annotated fragments and a Judge-LLM validates them. Foreign keys drive the iteration order across tables. Evaluated on 3 databases in 2 domains (abstract says "standard quality metrics", not named in the fetched page). — [arXiv 2506.01232](https://arxiv.org/abs/2506.01232)
- A CEUR paper (Vol-4348, paper 89) states that no public tool takes a relational schema without a target ontology and produces a semantically enriched ontology. It also reports an OOPS!-based evaluation of RIGOR output on Northwind. [snippet only] — [CEUR Vol-4348](https://ceur-ws.org/Vol-4348/paper89.pdf)
- BURR benchmark (Laskowski, Hladik, Portisch, Panse, Naumann; PACMMOD 3(6), DOI 10.1145/3769770; HPI says SIGMOD 2026, so the venue year is inconsistent across sources). It has 54 real database-ontology mapping scenarios plus a micro-benchmark, and systems must output an ontology and a D2RQ-style mapping. It introduces a mapping-based metric. Reported result: simple rule-based approaches currently outperform LLM-based systems. A corrigendum exists. — [HPI news](https://hpi.de/naumann/news/paper-accepted-at-sigmod-2026.html), [GitHub](https://github.com/HPI-Information-Systems/burr), [dblp-style record](https://rmarcus.info/dbscholar/papers/7366)
- Schema-to-ontology mapping with an existing ontology and LLM self-demonstrations: arXiv 2609.13776. [snippet only] — [arXiv](https://arxiv.org/pdf/2609.13776)

### Inferences
- Quality is measured against a reference mapping (BURR), so it checks structural fidelity to the schema, not whether the ontology separates differing readings. Your decision-point list needs its own evaluation (the executable probes).
- Direct mapping gives one class or property per element. Two columns with the same business meaning remain unrelated nodes, so the ambiguity structure is not captured.

### Gaps
- BURR metric definitions and per-system numbers were not read.
- No benchmark found that evaluates ontology utility for question answering (not mapping fidelity).

## 2. LLM-era systems (2023 to Dec 2026): construction, node/edge types, human involvement, gains

### Takeaway
Two families. (a) Ontology/KG layers over SQL (data.world benchmark, OBQC, NVIDIA auto-ontology) improve accuracy but are modeled mostly as one concept per entity. (b) Vendor semantic layers (dbt, LookML, Cortex Analyst, Genie, Fabric) are human-authored YAML or UI models, with LLM assistance for drafts only.

### Cited Findings
**Research / open source**
- Sequeda, Allemang, Jacob benchmark (arXiv 2311.07509; GRADES-NDA 2024). Insurance schema; questions split into 4 quadrants (low/high question complexity x low/high schema complexity). GPT-4 zero-shot over SQL got 16.7% accuracy; over a knowledge-graph representation (ontology + mappings, queried with SPARQL) 54.2%. SQL accuracy was 0% on high-schema-complexity questions versus about 36-39% with the KG. — [arXiv 2311.07509](https://arxiv.org/abs/2311.07509), [ar5iv](https://ar5iv.labs.arxiv.org/html/2311.07509)
- Allemang and Sequeda, "Increasing the Accuracy of LLM QA Systems with Ontologies" (arXiv 2405.11706). Ontology-based Query Check (OBQC) is deterministic, with no LLM. It extracts basic graph patterns from the SPARQL WHERE clause and runs SPARQL-implemented rules against the ontology: Domain, Range, Double Domain, Double Range, Domain-Range, Incorrect Property, plus IRI Output and Subject Output in SELECT. It uses only rdfs:domain, rdfs:range and rdfs:subClassOf. Each violation yields a templated English explanation passed to an LLM repair step. Accuracy rose from 42.88% first-time to 72.55% with repairs (80.56% counting "unknown" answers). Per quadrant after repair: 76.67 / 75.10 / 76.33 / 60.62. Rule share of invocations: Double Domain 37.47%, Domain-Range 22.78%. Limits: no unions/intersections, FILTER/UNION/subqueries excluded, assumes unstated classes are disjoint, one benchmark, GPT-4 zero-shot only. — [arXiv 2405.11706](https://arxiv.org/html/2405.11706v1)
- NVIDIA auto-ontology. Construction: (1) catalog ingest (tables, columns, keys, views, query history; embeds tables/columns in pgvector; optional PII tagging); (2) per-table pass (SQL value profiling; model proposes foreign keys, junction tables, column descriptions, term names); (3) cross-table pass (groups copies of a schema into "term families", links foreign keys to terms, keeps an inferred link only if the data confirms it; suggests SQL attributes from query history and bridge tables). Elements: Concept (term with description and synonyms), Mapping (column attributes linking terms to tables/columns), Relationship (joins incl. bridge tables), Metric (reviewed SQL attributes, e.g. margins), Lineage, Certification (expert approval). The page gives no formal node/edge schema. Stored in Postgres with pgvector, importable/exportable as "Apache Ossie YAML", and viewable as a semantic graph in a UI. Supports 11 engines. Human role: experts refine and certify via UI/API; "expert edits and certification remain essential". Query time: an agent loop with `retrieve` (terms, columns, definitions, join paths), `run_sql` (checks names against catalog), `submit` (validates and runs); also MCP, REST. No accuracy numbers on the fetched page. — [GitHub README](https://github.com/NVIDIA/auto-ontology)
- Neurosymbolic Join Resolution for Enterprise Text-to-SQL (Wiedmer et al., CEUR Vol-4293 paper 60). Small language models plus a symbolic Semantic Join Path Resolver over a schema-level knowledge graph. Five open-weight models from 1.7B to 31B. Reported: symbolic join resolution substantially improves execution accuracy for models of 8B or larger; evaluates join construction only. [from search summary; PDF not parsed] — [CEUR](https://ceur-ws.org/Vol-4293/paper60.pdf)
- "A Semantic-Layer-Mediated Agent for NL2SQL over Heterogeneous Enterprise Databases" (arXiv 2606.31041): inter-model joins declared once in a per-database join graph as typed edges, which a compiler uses to assemble joins. [snippet only] — [arXiv](https://arxiv.org/pdf/2606.31041)
- Neo4j semantic-layer text-to-SQL: semantic search finds an anchor table, then the graph supplies related tables and join columns; vendor-reported about 98% on multi-join questions (vendor demo, treat with caution). [snippet only] — [Neo4j blog](https://neo4j.com/blog/agentic-ai/how-a-neo4j-semantic-layer-makes-your-text-to-sql-agent-smarter-and-cheaper/)
- Schema-Refiner (anonymous ICLR 2026 submission, under review): builds a schema knowledge graph, uses community detection to recover column-level context, an LLM infers canonical semantics, identifies "ambiguity hotspots" and writes a disambiguated semantic layer as CREATE VIEW statements. Gains are authors' claims only. — [OpenReview PDF](https://openreview.net/pdf/3dd57ab1cf415fa6813fa398a23e1d497d33c4cb.pdf)
- EGRefine (arXiv 2605.00628): schema refinement as column renaming that maximizes execution accuracy, keeping query equivalence via views; an LLM screens column names for confusion risk. — [arXiv](https://arxiv.org/pdf/2605.00628)
- Synthetic column descriptions and their effect on text-to-SQL (arXiv 2408.04691). [snippet only, results not read] — [arXiv](https://arxiv.org/pdf/2408.04691)
- DB-Explore (arXiv 2503.04959): automated database exploration and instruction synthesis for text-to-SQL. [snippet only] — [arXiv](https://arxiv.org/html/2503.04959v2)

**Vendor semantic layers**
- dbt Semantic Layer / MetricFlow. Semantic models contain entities (types primary, foreign, unique, natural), dimensions, and measures. Entities are the join keys; MetricFlow builds a graph with semantic models as nodes and join paths as edges, and joins automatically. Dimensions must attach to a primary entity. Hand-authored YAML. dbt's blog claims join rendering avoids fan-out and chasm joins (mechanism not explained in sources found). — [semantic models](https://docs.getdbt.com/docs/build/semantic-models), [join logic](https://docs.getdbt.com/docs/build/join-logic), [blog](https://www.getdbt.com/blog/how-the-dbt-semantic-layer-works)
- LookML. Joins declare `relationship` (one_to_one, many_to_one, one_to_many, many_to_many; default many_to_one) so Looker can apply symmetric aggregates (on by default) to stay correct under fan-out. — [relationship best practice](https://docs.cloud.google.com/looker/docs/best-practices/how-to-use-the-relationship-parameter-correctly), [joins](https://docs.cloud.google.com/looker/docs/working-with-joins)
- Snowflake Cortex Analyst. YAML semantic model / semantic views with `verified_queries` (name, question, SQL over logical names). Docs say to add synonyms by hand for jargon and legacy names and warn that auto-generated synonyms often lower quality. Snowsight suggests verified queries from query history. — [VQR](https://docs.snowflake.com/en/user-guide/views-semantic/verified-query-repository), [editor](https://docs.snowflake.com/user-guide/views-semantic/editor), [YAML spec](https://docs.snowflake.com/en/user-guide/views-semantic/semantic-view-yaml-spec)
- Databricks Genie ontology. Two layers: modeled knowledge (Unity Catalog metric views, domains, pages, certification; human-governed) and learned knowledge (snippets extracted automatically from assets and usage, with an authority score from origin, usage and freshness). Modeled outranks learned. Metric views carry display names and synonyms. The page gives no node/edge schema and does not discuss synonyms in the ontology page. — [Genie ontology](https://docs.databricks.com/gcp/en/genie/genie-ontology), [blog](https://www.databricks.com/en/blog/operationalizing-genie-ontology-your-data-stack)
- Microsoft Fabric IQ ontology (preview): entity types, properties, relationships, constraints; data binding without copying data. One static binding per entity type, relationship types bound separately; can be generated from a Power BI semantic model, with relationship binding left as a manual step. — [overview](https://learn.microsoft.com/en-us/fabric/iq/ontology/overview), [binding](https://learn.microsoft.com/en-us/fabric/iq/ontology/how-to-bind-data), [generate](https://learn.microsoft.com/en-us/fabric/iq/ontology/concepts-generate)
- Not covered (no sources fetched): Cube, AtScale, Power BI/TMDL internals, vendor-reported gains for dbt/Cortex/Genie.

### Inferences
- NVIDIA auto-ontology is the nearest published analogue to your pipeline: LLM drafting plus data-confirmed links plus certification, stored relationally with an interchange YAML. But it models one Concept to Mapping to columns; a "term family" merges schema copies and does not enumerate competing readings.
- The only measured gains from an ontology layer are on a single insurance benchmark (16.7% to 54.2% to 72.55%), and the second step is a validator (OBQC) that checks consistency, not ambiguity. The "validate against the ontology, return a templated explanation, repair" loop is directly reusable for probe queries.
- Vendors converge on: hand-authored or lightly generated YAML, synonyms per metric/dimension, verified example queries, authority/certification ranking. Human curation is the norm everywhere.

### Gaps
- No accuracy numbers for NVIDIA auto-ontology, Cortex Analyst, Genie, or Fabric were found.
- Cube, AtScale, GraphRAG-style schema-graph text-to-SQL papers, and business-glossary induction were not searched in depth.

## 3. Explicit modeling of ambiguity (one term to several columns, tables, join paths, metric definitions)

### Takeaway
Ambiguity is handled mainly in three ways: (1) authority/precedence ranking, then asking the user on an unresolved conflict (Genie); (2) a coverage/answerability check (NVIDIA); (3) benchmarks and classifiers of lexical-schema ambiguity (CLARITY, GATekeeper, Schema-Refiner). No system found stores an explicit set of mutually exclusive readings with executable probes per decision point.

### Cited Findings
- Genie: conflicts resolved by source authority (certification, popularity, author); "If Genie can't resolve a conflict, it might ask you for clarification". Exact triggering logic is not documented. — [Genie ontology](https://docs.databricks.com/gcp/en/genie/genie-ontology)
- NVIDIA auto-ontology: `check_answerable` reports ontology coverage; when no term covers a concept (example: ad spend) the agent asks the user rather than guesses. It reconciles inconsistent definitions across systems into term families. This targets unanswerability and cross-system duplication, and the README does not describe one-term-to-many-columns. — [GitHub](https://github.com/NVIDIA/auto-ontology)
- CLARITY (arXiv 2604.22313, ACL Industry 2026): benchmark on Spider and BIRD. Ambiguous = a term linking to 2 or more schema entities (lexically or semantically); unanswerable = linking to none. Targets: column or column value; uni- or multi-facet. Each instance has a pivot term and a "schema target group" built by token overlap or embedding similarity. 6,392 (Spider) and 3,487 (BIRD) single-turn instances. Findings: detection near 99-100% but localization poor (AmbiSQL column match falls from 57.8% to 20.4% for multi-facet); few-shot with metadata raised GPT-5 multi-facet strict match from 5.2% to 60.1%. Value-level ambiguity excluded from SQL prediction. Automatic generation; human check on 448 samples, 81-100% agreement. — [arXiv](https://arxiv.org/html/2604.22313)
- AmbiSQL (arXiv 2508.15276, demo): interactive ambiguity detection and resolution for text-to-SQL. [snippet only] — [arXiv](https://arxiv.org/html/2508.15276v2)
- AmbiGraph-Eval (arXiv 2508.09631): 560 ambiguous Cypher queries, 9 LLMs; reasoning gives limited benefit. — [arXiv](https://arxiv.org/html/2508.09631v1)
- GATekeeper (AAU student thesis, not peer-reviewed): graph over schema elements plus a graph classifier predicting column ambiguity; execution accuracy 14.7% to 22.1% by filtering ambiguous queries. — [PDF](https://projekter.aau.dk/projekter/files/785256891/P10_Make_NLIDB_FINAL.pdf)
- Schema-Refiner (under review): ambiguity hotspots found by graph community detection; resolved by renaming views. — [OpenReview](https://openreview.net/pdf/3dd57ab1cf415fa6813fa398a23e1d497d33c4cb.pdf)
- BI tools: LookML `relationship` plus symmetric aggregates is the fan-out guard, which is about the same measure counted wrongly rather than the user's meaning. — [Looker docs](https://docs.cloud.google.com/looker/docs/best-practices/how-to-use-the-relationship-parameter-correctly). MetricFlow requires an explicit entity path for multi-hop dimensions, which is the documented way to disambiguate a route; how it picks among several candidate paths is not documented in the sources found. — [dbt docs](https://docs.getdbt.com/docs/build/join-logic)
- Snowflake: no documentation on ambiguous-term resolution found. Its mechanism is verified queries and hand-added synonyms. — [VQR](https://docs.snowflake.com/en/user-guide/views-semantic/verified-query-repository)
- Role-playing dimensions / Power BI inactive relationships / chasm and fan traps as named concepts: not researched; no source fetched.

### Inferences
- Existing ambiguity work is lexical (term to 2 or more columns). Ambiguity of computation (which aggregation, scope, join path, or filter) appears only implicitly (metric definitions, `relationship`, entity paths). Your "decision point with exclusive readings and probes" is not found as such, so it looks novel relative to what was surveyed.
- CLARITY's schema target group (a set of candidate elements per pivot term) is the closest published structure to a decision point's reading set, and could be reused for evaluation.

### Gaps
- No source for how Cortex Analyst, Fabric, Cube or AtScale respond to a term with several candidates.
- Did not search Amb-Spider or the AmbiQT-style benchmarks, or the literature on clarification questions in NLIDB.

## 4. Graph algorithms on schema graphs; keyword search over databases and multiple interpretations

### Takeaway
Keyword search systems enumerate many candidate connections (join networks or trees) and rank them; they treat multiple interpretations as a ranking problem, not as a user choice. Schema-graph path enumeration is also what the modern join-resolvers do.

### Cited Findings
- Two families: candidate-network methods (DBXplorer, DISCOVER: schema-based, join expressions over key-to-foreign-key links; DISCOVER's generator is proven complete and non-redundant up to size T) and Steiner-tree methods (BANKS: tuples as nodes, relationships as edges, answers are Steiner trees; NP-hard in general; BANKS-II bidirectional search; BLINKS bi-level index). — [VLDB 2010 Li et al.](https://pages.cs.wisc.edu/~jxli/includes/pubs/vldb2010.pdf), [Duke slides](https://courses.cs.duke.edu/fall03/cps196.3/lectures/keyword-2.pdf)
- DBXplorer and DISCOVER rank by number of joins alone; Hristidis, Gravano, Papakonstantinou (VLDB 2003) add IR-style ranking and relax the all-keywords-must-appear requirement. — [VLDB 2003 PDF](https://www.cs.columbia.edu/~gravano/Papers/2003/vldb03.pdf)
- Modern use: Neurosymbolic Join Resolution (symbolic join-path resolver over a schema KG) and Neo4j anchor-table plus graph expansion, as in Section 2.

### Inferences
- The multiple-interpretation handling in these systems is: enumerate all minimal connecting structures, rank by size/IR score, return top-k. For your pipeline, join-path enumeration over the FK graph (bounded length) is a standard way to generate the candidate join-path readings; ranking is a separate question.

### Gaps
- I found no source comparing how each classic system resolved ambiguous keyword interpretations, nor later work on presenting alternative interpretations to users (e.g. query forms, QUICK); not searched.

## 5. Standard vocabulary for concept, lexical cue, schema element, alternative reading, operation, exclusive alternatives

### Takeaway
Established vocabularies exist for each piece, but none packages "decision point with exclusive readings". Reasonable composition: SKOS or OntoLex for concept and cue, R2RML-style mappings for schema elements, SHACL sh:xone or OWL disjointness for exclusivity. This composition is my design suggestion, not something found in the literature.

### Cited Findings
- SHACL (W3C) has sh:xone ("exactly one of"), sh:or, sh:not; it uses closed-world validation, unlike OWL. — [SHACL spec](https://www.w3.org/TR/shacl/). A practitioner thread notes sh:xone violation messages are confusing to end users and that owl:disjointWith is checked in SHACL by generating SPARQL constraints. — [TopBraid thread](https://groups.google.com/g/topbraid-users/c/04w-ddzQ81I)
- OBQC's authors note the OWL open-world assumption does not guarantee disjointness, so they assume unstated classes are disjoint. — [arXiv 2405.11706](https://arxiv.org/html/2405.11706v1)
- SKOS (concepts, prefLabel/altLabel, exactMatch/closeMatch, Collection) — [SKOS reference](https://www.w3.org/TR/skos-reference/) [unfetched, background]. OntoLex-Lemon (LexicalEntry, LexicalSense, reference to ontology; Lexicography/vartrans modules for variation) — [OntoLex report](https://www.w3.org/2016/05/ontolex/) [unfetched, background]. A 2019 mailing-list post notes RDFS validation fails on OntoLex disjunctive domains and asks for a SHACL validator for OntoLex. — [W3C list](https://lists.w3.org/Archives/Public/public-ontolex/2019Apr/0009.html)
- Property-graph alternatives in the surveyed systems: dbt (semantic model nodes, entity-path edges), join graph with typed edges (arXiv 2606.31041), Fabric entity types and relationships, NVIDIA Postgres tables exported as YAML. — sources in Section 2.

### Inferences
- Suggested mapping (design, not found in the literature): concept = skos:Concept or a Metric/Entity node; lexical cue = ontolex:LexicalSense or skos:altLabel with an attached surface form; schema element = R2RML-style logicalTable/column reference; reading = a node holding operation (aggregation, grouping, scope, join path) plus a probe SQL; exclusivity = a group node with an xone-like constraint (SHACL sh:xone on a decision-point node, or a plain "exclusive group" edge). A plain relational/JSON store with YAML export, as in NVIDIA and the vendor tools, is enough; RDF/OWL reasoning is not needed (OBQC uses only RDFS domain/range/subClass).
- Support for "graph-based ontology" in the literature is real but narrow: it helps join paths (symbolic resolvers), consistency checking (OBQC) and governance (certification), not ambiguity detection.

### Gaps
- No source defines a standard representation of mutually exclusive readings; none of the specs were fetched in this session.
- Not checked: Apache Ossie YAML spec (name taken from the NVIDIA README; whether it is an established standard is unverified).
