"""Offline use cases per column and table, for matching at query time (pilot; see emb_match.py with DESC=u / p / up).

One job per database: the schema with sample values -> for every table and every non-key column, three SQL queries
that use it, each translated into the question a user would ask and the phrase in that question that stands for the
element.  The LLM sees no question of any benchmark and not the database name (AMBROSIA names contain the vague word).

    python usecase.py export [n_dev n_test]   # first n few-shot + first n sampled test databases -> task usecase1
    python usecase.py ingest                  # -> .cache/usecase1.json  {db: {element: {"u": [questions], "w": [phrases], "sql": [..]}}}
"""
import json, sys
import offline_llm as OL
from vector_index import CACHE

TASK, OUT, DBS = "usecase1", CACHE / "usecase1.json", CACHE / "usecase1_dbs.json"
PROMPT = """You prepare a database for a search system.  For each numbered table or column below, show how it is used.

Each line is a table with its columns, their types and a few stored values:
{schema}
Foreign keys: {fks}

Numbered elements:
{items}

For EVERY numbered element write 3 different use cases.  A use case is
  1. a valid SQLite query on this database in which this element is essential (selected, filtered on, grouped by,
     sorted by or aggregated; for a table: the query is about its rows).  Vary the three queries.
  2. the question a person who has never seen the schema would ask to get exactly this query.  Use everyday wording,
     but it must be clear that this element is meant and not another column or table of this database.
  3. the few words of that question that stand for this element, copied exactly from the question.
Return only a JSON object keyed by the element number; each value is a list of 3 lists [SQL, question, words], e.g.
{{"1": [["SELECT name FROM city WHERE founded < 1900", "Which cities were founded before 1900?", "founded"], [...], [...]], "2": [...]}}"""


def dbs(n_dev=10, n_test=10):
    if DBS.exists():
        return json.load(open(DBS))
    import emb_desc as ED
    all_ = ED.dbs(); test, dev = all_[:50], all_[50:]
    out = dev[:n_dev] + test[:n_test]
    json.dump(out, open(DBS, "w"))
    return out


def elements(db):
    fk = {c for pair in db.foreign_keys for c in pair}
    key = lambda c: c in fk or c.split(".")[-1] == "id" or c.endswith("_id")
    return db.tables + [c for c in sorted(db.columns) if not key(c)]


def export(n_dev="10", n_test="10"):
    from base_intents import load_database
    from pipeline import schema_text
    pr, n = {}, 0
    for k, name in enumerate(dbs(int(n_dev), int(n_test))):
        db = load_database(name); s, fk = schema_text(db); el = elements(db); n += len(el)
        items = "\n".join(f"{i + 1}. {'table' if '.' not in e else 'column'} {e}" for i, e in enumerate(el))
        pr[f"db{k:02d}"] = PROMPT.format(schema=s, fks=fk, items=items)
    print(OL.export(TASK, pr), "new jobs of", len(pr), "|", n, "elements | prompt tokens about", sum(len(p) for p in pr.values()) // 4)


def ingest():
    import sqlite3
    from base_intents import load_database
    OL.unbundle(TASK)
    ans, out, bad_sql, bad_w, miss = OL.collect(TASK), {}, 0, 0, 0
    for k, name in enumerate(dbs()):
        a = ans.get(f"db{k:02d}")
        if not isinstance(a, dict):
            continue
        db = load_database(name); con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True); out[name] = {}
        for i, e in enumerate(elements(db)):
            rows = [r for r in a.get(str(i + 1), []) if isinstance(r, list) and len(r) == 3 and all(isinstance(x, str) for x in r)]
            keep = []
            for sql, q, w in rows:
                try:
                    con.execute("EXPLAIN " + sql)                      # the query must be valid here
                except Exception:
                    bad_sql += 1; continue
                if w.lower() not in q.lower():
                    bad_w += 1; w = ""
                keep.append((sql, q, w))
            if not keep:
                miss += 1; continue
            out[name][e] = dict(u=[q for _, q, _ in keep], w=[w for _, _, w in keep if w], sql=[s for s, _, _ in keep])
        con.close()
    json.dump(out, open(OUT, "w"), indent=1)
    print(len(out), "databases,", sum(len(v) for v in out.values()), "elements,", sum(len(x["u"]) for v in out.values() for x in v.values()),
          "use cases | invalid SQL dropped", bad_sql, "| phrase not in question", bad_w, "| elements without a use case", miss)


if __name__ == "__main__":
    {"export": export, "ingest": ingest}[sys.argv[1]](*sys.argv[2:])
