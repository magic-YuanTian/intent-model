"""More training questions for the rule "a condition after 'A and B': the last one only, or both" (pilot 2026-12-10).

The rule groups "kinds of T by C" and 'condition on "W" over several tables' fire on clear questions that only join two
things with "and" (70 + 12 firings on clear AMBROSIA vague test questions).  The training rows had 192 open questions, all
of the form "two values + condition", and "none" rows that mostly have no "and" at all.  This step asks an offline
annotator, per rule group of a Spider training database, for open and resolved questions in several forms and for
questions that join two things with "and" WITHOUT leaving this choice open.

    python attach_data.py export <n databases>     # task attach1
    python attach_data.py build                    # -> .cache/attach1_pairs.json  [(question, group text, 0 none / 1 named / 2 open)]
"""
import json, random, sys
import offline_llm as OL, trigger_data as TD, triggers as TR
from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE

TASK, PLACES, OUT = "attach1", CACHE / "attach1_places.json", CACHE / "attach1_pairs.json"
PROMPT = """You are writing training questions for a text-to-SQL system. Users ask in plain English and never see the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}

A question like "Show the nurses and doctors who earn over 50k" has two readings: the condition applies to the last-named
thing only (all nurses, plus the doctors over 50k), or to both. Below are places in this database where this can happen:
the two things are two KINDS of rows of one table (two values of the listed column), or rows of two of the listed tables.

For each numbered place write, as a real user would (natural nouns, no column names with underscores, varied wording):
  "open": 3 different questions that name two such things joined by "and" / "or" / "as well as" and then ONE condition,
          so that the condition could apply to the last one only or to both. Vary the form: condition as a relative
          clause, as a "with ..." phrase, as an adjective in front of the first thing ("Spanish-speaking chefs and waiters").
  "resolved": 3 questions, each a rewrite of one open question so that exactly one reading fits
          (e.g. repeat the condition for each thing; "... where either ..."; or state it only for one and say "all" for the other).
  "joined": 6 questions about the SAME table(s) that contain "and" (or a comma list) but have nothing to decide here:
          2 that join the two things and have NO condition after them ("List all the cats and dogs."),
          2 that ask for two properties of one thing ("the name and price of each toy", "which author and publisher released Dune?"),
          2 whose only condition clearly belongs to something else or to one named item ("the shop and aisle where item 12 is kept").
If a place allows no natural question, return empty lists for it.

Places:
{places}

Return JSON only:
{{"places": [{{"n": 1, "open": ["...", "...", "..."], "resolved": ["...", "...", "..."], "joined": ["...", "...", "...", "...", "...", "..."]}}]}}"""
RULE = lambda t: t["name"].startswith("kinds of") or t["name"].startswith("condition on")


def train_dbs():
    out = set()
    for t in ("train", "train2", "scope", "scope2", "scope3", "new4", "new5", "m2m", "etop", "grid1", "gaps1"):
        out |= set(json.load(open(CACHE / f"trigdata_{t}_places.json")))
    return sorted(d for d in out if not d.startswith(("amb__", "bird__")))


def export(n):
    rng = random.Random(0); names = train_dbs(); rng.shuffle(names)
    fr = json.load(open(PLACES)) if PLACES.exists() else {}
    jobs = {}
    for name in names:
        if len(fr) >= n:
            break
        if name in fr:
            continue
        db = load_database(name); ts = [t for t in TR.triggers(db) if RULE(t)]
        kinds, conds = [t for t in ts if t["name"].startswith("kinds")], [t for t in ts if t["name"].startswith("cond")]
        rng.shuffle(kinds); rng.shuffle(conds); pick = kinds[:2] + conds[:1]
        if not pick:
            continue
        fr[name] = pick; lines = []
        for i, t in enumerate(pick):
            if t["name"].startswith("kinds"):
                c = db.columns[t["elements"][0]]
                lines.append(f"{i + 1}. kinds of rows of table {c.table}, told apart by column {c.name}; some of its values: {list(c.values)[:8]}")
            else:
                lines.append(f"{i + 1}. rows of two of these tables (they all have {t['name'].split(' over')[0].replace('condition on ', '')}): {sorted({e.split('.')[0] for e in t['elements']})}")
        jobs[name] = PROMPT.format(db=name, schema=schema_text(db)[0], places="\n".join(lines))
    json.dump(fr, open(PLACES, "w"), indent=1)
    print(OL.export(TASK, jobs), "new jobs;", len(fr), "databases;", sum(len(v) for v in fr.values()), "places; prompt tokens about", sum(len(p) for p in jobs.values()) // 4)


def build():
    OL.unbundle(TASK)
    fr, rows = json.load(open(PLACES)), []
    for name, a in OL.collect(TASK).items():
        for p in (a.get("places", []) if isinstance(a, dict) else []):
            try:
                t = fr[name][int(p["n"]) - 1]
            except Exception:
                continue
            for key, y in (("open", 2), ("resolved", 1), ("joined", 0)):
                rows += [(str(q), TD.text(t), y, name) for q in (p.get(key) or []) if isinstance(q, str) and q.strip()]
    json.dump(rows, open(OUT, "w"), indent=1)
    import collections
    print(len(rows), "rows", collections.Counter(y for _, _, y, _ in rows), len({d for *_, d in rows}), "databases")


if __name__ == "__main__":
    export(int(sys.argv[2])) if sys.argv[1] == "export" else build()
