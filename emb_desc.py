"""Offline column descriptions by an LLM, for embedding matching at query time (pilot; see emb_match.py with DESC=...).

One job per database: the schema with sample values -> for every column and table, one sentence on what it stores and
a few everyday phrases a user could use for it.  The LLM never sees a question.

    python emb_desc.py export     # 50 sampled AMBROSIA vague test databases + the 21 few-shot databases -> task col_desc1
    python emb_desc.py ingest     # -> .cache/col_desc1.json  {db: {element: {"d": sentence, "w": [phrases]}}}
"""
import json, pickle, sys
import offline_llm as OL
from vector_index import CACHE

TASK, OUT = "col_desc1", CACHE / "col_desc1.json"
PROMPT = """You document a database so that people who do not know its schema can find the right column.

Database "{db}".  Each line is a table with its columns, their types and a few stored values:
{schema}
Foreign keys: {fks}

For EVERY table and EVERY column, write
  "d": one plain sentence that says what it stores (use the stored values to decide what it really means),
  "w": 3 to 6 everyday words or short phrases a person could use in a question when they mean this column or table,
       from specific to general (for example for hire_date: "hire date", "when they joined", "start date", "date").
Return only a JSON object. Keys are "table" for a table and "table.column" for a column, exactly as written above, e.g.
{{"cities": {{"d": "...", "w": ["...", "..."]}}, "cities.cityname": {{"d": "...", "w": ["..."]}}}}"""


def dbs():
    import baseline_llm2 as B
    test = sorted({d for _, d, _, _ in B.items("ambv")})
    dev = sorted({f["db"] for f in pickle.load(open(CACHE / "detfeats_T10_ambrosia-dev.pkl", "rb"))})
    return test + dev


def export():
    from base_intents import load_database
    from pipeline import schema_text
    pr = {}
    for n in dbs():
        s, fk = schema_text(load_database(n))
        pr[n] = PROMPT.format(db=n, schema=s, fks=fk)
    print(OL.export(TASK, pr), "new jobs of", len(pr), "| prompt tokens about", sum(len(p) for p in pr.values()) // 4)


def ingest():
    from base_intents import load_database
    OL.unbundle(TASK)
    ans, out, miss = OL.collect(TASK), {}, 0
    for n in dbs():
        a = ans.get(n)
        if not isinstance(a, dict):
            continue
        db = load_database(n); want = sorted(db.columns) + db.tables
        a = {k.lower(): v for k, v in a.items() if isinstance(v, dict) and isinstance(v.get("d"), str)}
        out[n] = {k: dict(d=a[k]["d"], w=[x for x in a[k].get("w", []) if isinstance(x, str)][:6]) for k in want if k in a}
        miss += len(want) - len(out[n])
    json.dump(out, open(OUT, "w"), indent=1)
    print(len(out), "databases,", sum(len(v) for v in out.values()), "elements described,", miss, "missing")


if __name__ == "__main__":
    {"export": export, "ingest": ingest}[sys.argv[1]]()
