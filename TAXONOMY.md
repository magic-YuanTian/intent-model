# Ambiguity taxonomy for text-to-SQL (v1)

Design rule: a few general kinds that combine, not a list of special cases. A concrete ambiguity is
**kind x slot**, and one question may carry several. v0 (23 separate types) is superseded; its types
appear below only as examples of combinations.

## Definition

A question is a combination of base intents (`base_intents.py`: select / filter / value / agg / count /
group / order / join) plus operators. It is **ambiguous** when its wording leaves one slot open and the
database offers two or more **mutually exclusive readings** that give different results.

Every ambiguity has three parts:

- **trigger**: the structure in the database that makes the readings possible (enumerated offline);
- **readings**: the exclusive alternatives, each a set of base intents and operators;
- **cue**: what in the question leaves the slot open.

## Three kinds

| Kind | The readings differ in | Trigger (offline) | Cue (online) |
|---|---|---|---|
| **E. Element** | which schema element fills a slot: column, table, join path, or value | several elements that one expression can name | a broad word that fits more than one element |
| **O. Operation** | how the same elements are combined: which operator applies, and to what | a relation that admits two computations (many-to-many, one-to-many, shared attribute, stored summary) | a quantifier, coordination, or aggregate word without a stated operator |
| **X. Extent** | where a condition draws its line: threshold, range, or how many | an ordered column (number or date) with no stated cut-off | a gradable word ("recent", "large", "top") |

## Slots

The slot is the base-intent position the readings compete for:

`select` (what to show) - `filter` (what is constrained, and by which value) - `group` -
`order` - `aggregate` - `join` (how tables connect).

## Kind x slot: the common combinations

| Kind | Slot | Trigger | Exclusive readings | Example |
|---|---|---|---|---|
| E | select / filter / group / order | columns of one table under one word | column a / column b | "departure time": scheduled or actual; "best students": by GPA or test score |
| E | any | tables under one word | table a / table b | "artists": bands or musicians |
| E | any | the same kind of column in several tables | a.col / b.col | "city": headquarters city or airport city |
| E | join | two foreign keys or two paths between the same tables | path 1 / path 2 | "the flight's airport": source or destination |
| E | filter (value) | a literal found in several columns, or several matching values | col a = v / col b = v | "Washington": city or state |
| O | group / aggregate | many-to-many relation | per entity / common to all entities | "instruments every technician uses" |
| O | filter | two elements that share an attribute | condition on one conjunct / on both | "buffets and coffee shops open at 7:30" |
| O | aggregate | one-to-many join | over rows / over distinct entities; per child / per parent | "how many customers ordered"; "average order value per customer" |
| O | aggregate | a stored summary that can also be computed | read the column / aggregate detail rows | "total sales" |
| O | filter | two values or two conditions | and / or | "students in math and physics" |
| X | filter | numeric or date column | different cut-offs or ranges | "recent orders"; "sales last year" |
| X | filter | a derived quantity: rows per parent, time between two dates | different cut-offs | "students with many pets"; "a long stay" |
| O | filter | two named values of one attribute over the rows of one thing | both / either | "makers with 4 and 8 cylinder cars" |
| O | aggregate | a numeric column in a table with several rows per group | largest group total / group of the largest single row | "the year with the most births" |
| O | filter | three conditions joined by and with or (no structure needed) | A and (B or C) / (A and B) or C | "8 cylinders and over 150 hp or over 4000 lb" |
| X | order | ranking column | top 1 / top k / all tied | "the top customers" |

Anything else is written as a combination, not as a new type. Examples: "which date" is E on a filter
slot; "name or id" is E on the select slot; an attachment question over two tables that also share a
broad word is O (filter) + E (table).

## Not targets

- Readings that a convention settles (inclusive vs exclusive bounds, exact vs partial string match,
  output order and formatting, whether to show the aggregate next to the entity). They stay out of the
  detector: flagging them would make almost every question ambiguous.
- Unanswerable questions, missing outside knowledge, false presuppositions, annotation errors.

## What this means for the intent space

- Kind E needs nothing new: the readings are existing atoms on different elements.
- Kind O needs the operators to be explicit in the intent space so that two readings are two different
  intent sets: `distinct`, `per-entity vs for-all` (division), `aggregate level`, `and / or`,
  `stored vs computed`. These are operators over atoms, not new atom types.
- Kind X needs a marker on filter / order atoms that the bound is unspecified.

## Where the pipeline stands

| Kind x slot | Groups built | Evaluated | Existing data |
|---|---|---|---|
| E, columns of one table; E, tables | yes | yes | AmbiQT column / table, AMBROSIA vague |
| E, columns across tables | candidates cached, not in the group space | pilot only | none |
| E, join | partly (sibling references) | no | AmbiQT join (unused) |
| E, value | no | no | none |
| O, many-to-many; O, shared attribute | no | no | AMBROSIA scope, attachment (unused) |
| O, stored vs computed | no | no | AmbiQT precomputed aggregates (unused) |
| O, distinct / level / and-or | no | no | none |
| X | no | no | none |

Our own data (`evalset.py`) is generated per kind x slot from the triggers of each database, so every
row of this table gets test questions regardless of what benchmarks exist.

## Literature (first pass)

Read (taxonomy section only):

- AmbiSQL (arXiv 2508.15276). Database-sourced: AmbiSchema (which table/column for filtering, ranking,
  aggregation; "oldest user": age or registration date) -> E (column, table); AmbiValue (the mention does not
  match the stored form; "New York City" vs "NYC") -> E (value), and a value-normalisation problem we treat as
  boundary when only one value fits; AmbiIntent (the SQL operation is unclear; "users by registration
  date") -> covered as O on a slot; kept out as a separate type. LLM-sourced: AmbiSource, AmbiContext, AmbiFallacy (outside
  knowledge, false presupposition) -> boundary, not ambiguity over the database; AmbiRef (temporal /
  spatial granularity) -> X.
- ARCS (arXiv 2610.09396). Two dimensions: linguistic (semantic: polysemy, vague predicates; syntactic:
  modifier attachment) and database (column, table incl. join paths, value incl. numeric thresholds,
  computation). Eight types in total; only the top level was readable. Maps to E (column, table, join, value), X, O. Their
  "linguistic x database" split matches our "cue x trigger" split.
- AmbiQT (Bhaskar et al., 2023): column, table, join, precomputed aggregates -> E (column, table, join), O (stored vs computed).
- AMBROSIA (Saparina and Lapata, 2024): scope, attachment, vagueness -> O (many-to-many), O (shared attribute), E.

Not read yet:

- Gomm, Wolff, Hulsebos (arXiv 2511.04584): ambiguity vs cooperative underspecification over 15
  benchmarks; relevant to open question 1 (the PDF could not be parsed; try the HTML version).
- CLARITY (arXiv 2604.22313): several ambiguities in one question, over columns and values.
- Jin et al. (CIDR 2026) and the BIRD noise study (arXiv 2402.12243): annotation-error audits; a source
  of real ambiguous questions for the "discover from disagreement" route.

Both taxonomies read so far fit into E / O / X; neither is organised as kind x slot.
