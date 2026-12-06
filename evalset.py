"""A general builder of ambiguity test questions for any database, independent of our pipeline.

Step 1 (generate, one job per database): from the schema alone, list every word that could refer to two
  or more different schema elements, and write ambiguous / clear questions around each, plus plain ones.
Step 2 (verify, blind): another annotator sees only the schema and a shuffled list of questions (the
  generated ones, optionally mixed with a benchmark's own questions) and labels each one.
A generated question is kept when the blind label agrees with the label it was written for.

    python evalset.py export-gen <tag> <db> ...      # jobs for a subagent (offline-llm skill)
    python evalset.py export-verify <tag>            # after the generation answers exist
    python evalset.py build <tag>                    # -> .cache/evalset_<tag>.json and agreement numbers
"""
import json, random, sys
import offline_llm as OL
from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE

DEF = """A question is AMBIGUOUS for this database when it admits two or more readings that a careful analyst
would each find reasonable, the wording does not select one of them, and the readings give different
answers. The readings may differ in which schema element is meant, in how the same elements are
combined, or in where a gradable condition draws its line. A question is CLEAR when a careful analyst
would write the same SQL without asking back: the wording selects one reading, or only one reading
fits the schema, or an everyday convention settles it. Needing a join, a filter value or an aggregate
does not by itself make a question ambiguous."""

KINDS = """Kinds of ambiguity (TAXONOMY.md):
E  element:   one expression can name two or more schema elements - columns of one table, columns in
              different tables, tables, join paths between the same tables, or a value found in several
              columns. Readings: use element a / element b.
O  operation: the same elements can be combined in two ways. Readings: per entity / common to all
              entities (many-to-many relation); a condition on one conjunct / on both (two elements that
              share an attribute); over rows / over distinct entities, or per child / per parent
              (one-to-many join); read a stored summary / compute it from detail rows; and / or.
X  extent:    a gradable word with no stated cut-off on a numeric or date column ("recent", "large",
              "top"). Readings: different thresholds, ranges, or how many rows."""

GEN = """You are building test questions for a text-to-SQL system. Users ask in plain English and never see
the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}

""" + DEF + """

""" + KINDS + """

1. List the ambiguity sources this database really has, at most 9, covering every kind that applies
   (do not force a kind the schema does not support). For each: the kind, the slot it affects (select,
   filter, group, order, aggregate or join), the cue word or construction, and the exclusive readings,
   each stated with the schema elements it uses.
2. For each source write questions a real user could ask. Every question must be a normal, complete
   request with ordinary context (entities, conditions); never a bare "list all the names".
   - "open": the context does not select a reading, so the question is AMBIGUOUS;
   - "resolved": the same request reworded so that exactly one reading fits, so it is CLEAR. Write one
     for each of two different readings.
   Do not copy column names with underscores; write the way people talk.
3. Write 4 "plain" questions that touch none of the sources and are CLEAR.

Return JSON only:
{{"sources": [{{"n": 1, "kind": "E|O|X", "slot": "...", "cue": "...", "readings": ["...", "..."]}}],
  "questions": [{{"q": "...", "type": "open|resolved|plain", "source": <n or null>, "reading": <index or null>}}]}}"""

VER = """You are labelling questions for a text-to-SQL study. Users ask in plain English and never see the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}

""" + DEF + """

""" + KINDS + """

Label every question below independently. For an AMBIGUOUS question give its kind (E, O or X) and the
competing readings.

Questions:
{questions}

Return JSON only: {{"labels": [{{"n": <question number>, "ambiguous": true|false, "kind": "E|O|X|null", "elements": ["reading 1", "reading 2"]}}]}}"""


def schema(name):
    return schema_text(load_database(name))[0]


def export_gen(tag, names):
    print(OL.export(f"evalgen_{tag}", {n: GEN.format(db=n, schema=schema(n)) for n in names}), "generation jobs")


def mixed(tag, name, gen, extra):
    """Shuffled question list for the blind pass: generated + the benchmark's own (extra)."""
    qs = [dict(q=x["q"], src="gen", type=x.get("type"), source=x.get("source")) for x in gen.get("questions", []) if x.get("q")]
    qs += [dict(q=q, src="bench", label=l) for q, l in extra.get(name, [])]
    random.Random(f"{tag}:{name}").shuffle(qs)
    return qs


def bench_rows(names):
    """The benchmark's own questions on these databases (AMBROSIA here; any {db: [(q, label)]} works)."""
    import ambrosia
    out = {}
    for r in ambrosia.test_rows(split="test"):
        if r["db"] in names:
            out.setdefault(r["db"], []).append((r["question"], bool(r["label"])))
    return out


def export_verify(tag, with_bench=True):
    gen = OL.collect(f"evalgen_{tag}")
    extra = bench_rows(set(gen)) if with_bench else {}
    jobs = {}
    for n, g in gen.items():
        qs = mixed(tag, n, g, extra)
        jobs[n] = VER.format(db=n, schema=schema(n), questions="\n".join(f"{i + 1}. {x['q']}" for i, x in enumerate(qs)))
    print(OL.export(f"evalver_{tag}", jobs), "verification jobs")


def build(tag, with_bench=True):
    gen, ver = OL.collect(f"evalgen_{tag}"), OL.collect(f"evalver_{tag}")
    extra = bench_rows(set(gen)) if with_bench else {}
    rows = []
    for n, g in gen.items():
        qs = mixed(tag, n, g, extra)
        lab = {int(x["n"]): x for x in ver.get(n, {}).get("labels", []) if str(x.get("n", "")).isdigit() or isinstance(x.get("n"), int)}
        for i, x in enumerate(qs):
            v = lab.get(i + 1)
            if v is None:
                continue
            want = x["label"] if x["src"] == "bench" else x["type"] == "open"
            rows.append(dict(db=n, q=x["q"], src=x["src"], type=x.get("type", ""), label=bool(want),
                             blind=bool(v.get("ambiguous")), blind_kind=v.get("kind"), elements=v.get("elements", [])))
    kinds = {(n, x.get("n")): x.get("kind", "?") for n, g in gen.items() for x in g.get("sources", [])}
    src_of = {(n, x["q"]): x.get("source") for n, g in gen.items() for x in g.get("questions", []) if x.get("q")}
    for r in rows:
        r["kind"] = kinds.get((r["db"], src_of.get((r["db"], r["q"]))), "") if r["src"] == "gen" else ""
    for k in sorted({r["kind"] for r in rows if r["kind"]}):
        o = [r for r in rows if r["kind"] == k and r["type"] == "open"]; c = [r for r in rows if r["kind"] == k and r["type"] != "open"]
        print(f"  kind {k}: {len(o)} open, blind says ambiguous {sum(r['blind'] for r in o)}; {len(c)} resolved, blind says ambiguous {sum(r['blind'] for r in c)}")
    json.dump(dict(sources={n: g.get("sources", []) for n, g in gen.items()}, rows=rows), open(CACHE / f"evalset_{tag}.json", "w"), indent=1)
    for src in ("gen", "bench"):
        for want in (True, False):
            s = [r for r in rows if r["src"] == src and r["label"] == want]
            if s:
                print(f"{src:5s} written/labelled as {'ambiguous' if want else 'clear    '}: {len(s):4d} questions, blind annotator agrees on {100 * sum(r['blind'] == want for r in s) / len(s):.0f}%")
    for t in ("open", "resolved", "one", "all", "plain"):
        s = [r for r in rows if r["type"] == t]
        if s:
            print(f"  generated '{t}': {len(s)} questions, blind says ambiguous for {100 * sum(r['blind'] for r in s) / len(s):.0f}%")


if __name__ == "__main__":
    cmd, tag = sys.argv[1], sys.argv[2]
    if cmd == "export-gen":
        export_gen(tag, sys.argv[3:])
    elif cmd == "export-verify":
        export_verify(tag)
    else:
        build(tag)
