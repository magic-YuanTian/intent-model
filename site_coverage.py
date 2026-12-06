"""How complete is the offline stage?  An independent annotator writes ambiguous questions for a database
from the taxonomy alone (it never sees our groups or triggers); we then check how many of those
ambiguities correspond to a site we enumerated (coverage) and how many the detector reports (end to end).

    python site_coverage.py gen <tag> <db> ...     # jobs: write questions            (task cover_gen_<tag>)
    python site_coverage.py match <tag>            # jobs: map each ambiguity to one of our sites, or none (task cover_match_<tag>)
    python site_coverage.py score <tag>            # coverage, detection, false alarms
"""
import collections, json, sys
import offline_llm as OL
from vector_index import CACHE

GEN = """You are building a test set for ambiguity detection in text-to-SQL. Users ask in plain English and
never see the schema.

A question is AMBIGUOUS when its wording leaves something open and this database offers two or more
mutually exclusive readings that a reasonable user could intend and that give different results.
Three kinds:
  E (element):   the readings use different schema elements: another column, table, join path or value
                 (e.g. "departure time": scheduled or actual; "the flight's airport": source or destination).
  O (operation): the readings use the same elements but combine them differently (e.g. "the instruments
                 every technician uses": listed per technician, or those common to all; "buffets and coffee
                 shops open at 7:30": the condition on the last one or on both; counting rows or distinct
                 things; reading a stored total or computing it; and / or).
  X (extent):    a vague word needs a cut-off that the question does not give ("recent orders", "large
                 cities", "the top customers").
Not ambiguous: differences a convention settles (inclusive bounds, partial string match, output order or
format), unanswerable questions, missing outside knowledge.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}

Study this database and write the ambiguous questions a real user could plausibly ask of it. Look for
every place where the schema itself makes two readings possible; do not force a kind the schema does not
support. Write 8 ambiguous questions that are as different from one another as the database allows
(different places in the schema, different kinds), and 4 clear questions of similar style and difficulty
that have a single reading.

Return JSON only:
{{"ambiguous": [{{"q": "...", "kind": "E" or "O" or "X",
                 "readings": ["short description of reading 1", "short description of reading 2"],
                 "elements": ["table.column or table that the readings differ on or revolve around", "..."]}}],
  "clear": ["...", "...", "...", "..."]}}"""

MATCH = """An annotator wrote ambiguous questions for a database, each with its readings. Separately, a system
listed "sites": places of the database where it believes questions can be ambiguous, each with the
readings it has in mind. For every question decide which site, if any, expresses THE SAME ambiguity:
the site's readings must be the question's readings (same competing columns / tables / join paths for
kind E; the same two ways of combining for kind O; a cut-off on the same column for kind X). A site that
merely involves the same tables does not count. If several sites fit, give the best one.

Database: {db}
Schema:
{schema}

Sites:
{sites}

Questions:
{qs}

Return JSON only, one entry per question number: {{"1": {{"site": site number or null, "why": "a few words"}}, ...}}"""


def gen(tag, names):
    from base_intents import load_database
    from pipeline import schema_text
    print(OL.export(f"cover_gen_{tag}", {n: GEN.format(db=n, schema=schema_text(load_database(n))[0]) for n in names}), "new jobs")


def questions(tag):
    """[{db, q, label, kind, readings, elements}]"""
    out = []
    for db, a in OL.collect(f"cover_gen_{tag}").items():
        for x in a.get("ambiguous", []):
            out.append(dict(db=db, q=x["q"], label=True, kind=x.get("kind", "?"), readings=x.get("readings", []), elements=x.get("elements", [])))
        out += [dict(db=db, q=q, label=False, kind="", readings=[], elements=[]) for q in a.get("clear", [])]
    return out


def sites(db):
    """Every site the detector can fire on: element groups (with their strength) and triggers."""
    import detector as D
    d = D.Detector(db)
    out = [dict(type="group", kind="E", text="E: one word for several elements: " + " | ".join(g["members"]) +
                (f"  (words: {', '.join(g['phrases'][:3])})" if g["phrases"] else ""), strong=g["raw"] / d.top >= 0.5) for g in d.groups]
    out += [dict(type="trigger", kind=t["kind"], text=t["text"], strong=True) for t in d.triggers]
    return out


def match(tag):
    from base_intents import load_database
    from pipeline import schema_text
    by = collections.defaultdict(list)
    for r in questions(tag):
        if r["label"]:
            by[r["db"]].append(r)
    jobs, frozen = {}, {}
    for db, rs in by.items():
        S = sites(db); frozen[db] = S
        jobs[db] = MATCH.format(db=db, schema=schema_text(load_database(db))[0],
                                sites="\n".join(f"{i + 1}. {s['text']}" for i, s in enumerate(S)) or "(none)",
                                qs="\n".join(f"{i + 1}. [{r['kind']}] {r['q']}\n   readings: " + " ; ".join(r["readings"]) for i, r in enumerate(rs)))
    json.dump(frozen, open(CACHE / f"cover_sites_{tag}.json", "w"), indent=1)
    print(OL.export(f"cover_match_{tag}", jobs), "new jobs;", sum(len(s) for s in frozen.values()), "sites in", len(frozen), "databases")


def _rounds(tag):
    """Later matching rounds that exist: [(frozen sites file, task)], round 2 first."""
    out, n = [], 2
    while (CACHE / f"cover_sites{n}_{tag}.json").exists():
        out.append((CACHE / f"cover_sites{n}_{tag}.json", f"cover_match{n}_{tag}")); n += 1
    return out


def rematch(tag):
    """After new sites were added: ask again, only for the ambiguities without a site, only about the new sites.
    Each call is a new round (files cover_sites<n>_<tag>.json, task cover_match<n>_<tag>)."""
    from base_intents import load_database
    from pipeline import schema_text
    old = json.load(open(CACHE / f"cover_sites_{tag}.json")); M = OL.collect(f"cover_match_{tag}")
    rounds = [(json.load(open(p)), OL.collect(t)) for p, t in _rounds(tag)]
    n = len(rounds) + 2
    by = collections.defaultdict(list)
    for r in questions(tag):
        if r["label"]:
            by[r["db"]].append(r)
    jobs, frozen = {}, {}
    for db, rs in by.items():
        have = {s["text"] for s in old[db]} | {s["text"] for S2, _ in rounds for s in S2.get(db, {}).get("sites", [])}
        new = [s for s in sites(db) if s["text"] not in have]
        done = {i for i in range(len(rs)) if isinstance(((M.get(db) or {}).get(str(i + 1)) or {}).get("site"), int)}
        for S2, M2 in rounds:
            for j, i in enumerate(S2.get(db, {}).get("questions", [])):
                if isinstance((((M2.get(db) or {}).get(str(j + 1))) or {}).get("site"), int):
                    done.add(i)
        todo = [(i, r) for i, r in enumerate(rs) if i not in done]
        frozen[db] = dict(sites=new, questions=[i for i, _ in todo])
        if new and todo:
            jobs[db] = MATCH.format(db=db, schema=schema_text(load_database(db))[0],
                                    sites="\n".join(f"{i + 1}. {s['text']}" for i, s in enumerate(new)),
                                    qs="\n".join(f"{j + 1}. [{r['kind']}] {r['q']}\n   readings: " + " ; ".join(r["readings"]) for j, (_, r) in enumerate(todo)))
    json.dump(frozen, open(CACHE / f"cover_sites{n}_{tag}.json", "w"), indent=1)
    print(f"round {n}:", OL.export(f"cover_match{n}_{tag}", jobs), "new jobs;", sum(len(f["sites"]) for f in frozen.values()), "new sites;", sum(len(f["questions"]) for f in frozen.values()), "questions")


def score(tag):
    import numpy as np, detector as D
    Q = questions(tag); M = OL.collect(f"cover_match_{tag}"); S = json.load(open(CACHE / f"cover_sites_{tag}.json"))
    rounds = [(json.load(open(p)), OL.collect(t)) for p, t in _rounds(tag)]
    by = collections.defaultdict(list)
    for r in Q:
        by[r["db"]].append(r)
    for db, rs in by.items():
        amb = [r for r in rs if r["label"]]
        for i, r in enumerate(amb):
            m = (M.get(db) or {}).get(str(i + 1)) or {}
            s = m.get("site")
            r["site"] = S[db][s - 1] if isinstance(s, int) and 1 <= s <= len(S[db]) else None
            r["new_site"] = False
        for S2, M2 in rounds:                                              # later rounds: sites added later
            for j, i in enumerate(S2.get(db, {}).get("questions", [])):
                s_ = (((M2.get(db) or {}).get(str(j + 1))) or {}).get("site")
                if isinstance(s_, int) and 1 <= s_ <= len(S2[db]["sites"]):
                    amb[i]["site"] = S2[db]["sites"][s_ - 1]; amb[i]["new_site"] = True
        for r, f in zip(rs, D.Detector(db).features([r["q"] for r in rs])):
            r["score"] = D.score(f, True)
    amb = [r for r in Q if r["label"]]; clear = [r for r in Q if not r["label"]]
    pct = lambda xs: f"{100 * np.mean(xs):.0f}% ({int(sum(xs))}/{len(xs)})" if len(xs) else "-"
    print(f"{len(by)} databases, {len(amb)} ambiguous and {len(clear)} clear questions")
    print("false alarms on clear questions:", pct([r["score"] >= .5 for r in clear]))
    print(f"{'kind':6s} {'n':>3s}  {'has a site':>14s}  {'site can fire':>14s}  {'detected':>14s}  {'detected | site':>16s}  {'detected | no site':>18s}")
    for k in ("E", "O", "X", "all"):
        rs = [r for r in amb if k == "all" or r["kind"] == k]
        print(f"{k:6s} {len(rs):3d}  {pct([r['site'] is not None for r in rs]):>14s}  {pct([bool(r['site'] and r['site']['strong']) for r in rs]):>14s}  "
              f"{pct([r['score'] >= .5 for r in rs]):>14s}  {pct([r['score'] >= .5 for r in rs if r['site']]):>16s}  {pct([r['score'] >= .5 for r in rs if not r['site']]):>18s}")
    json.dump(Q, open(CACHE / f"cover_result_{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    {"gen": lambda: gen(sys.argv[2], sys.argv[3:]), "match": lambda: match(sys.argv[2]), "score": lambda: score(sys.argv[2]), "rematch": lambda: rematch(sys.argv[2])}[sys.argv[1]]()
