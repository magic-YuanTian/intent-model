"""Words that can mean columns in different tables (TAXONOMY.md, kind E, "the same kind of column in
several tables"), proposed offline by an LLM, one job per database.

`cross.py` finds these by name only (same name, or one name ends with the other).  This step adds the
ones whose names differ: a date of the reader and a date of the subscription, the city of a person
and the location of the place they work at.  The result is used exactly like the name-based
candidates: one trigger `"<word>" in several tables` per entry (triggers.py), read by the same model.

    python related.py export <db> [<db> ...]     # then answer the jobs (offline-llm skill)
    python related.py ingest <db> [<db> ...]
"""
import json, re, sys
import offline_llm as OL
from vector_index import CACHE

TASK = "related"
MAX_MEMBERS = 4

PROMPT = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Find every everyday WORD that such a user could say in a question and that could equally mean a
column of one table or a column of ANOTHER table. All of these must hold:
  1. the columns are in different tables and hold the same kind of value (both dates, both places,
     both amounts, both names, both descriptions, both ranks, ...);
  2. the tables are related (joined directly or through one other table), so one question can
     involve both things, and the word alone does not say whose value is meant;
  3. the columns are not ids or keys, and they are not two ends of one relationship.
Examples: guest.city and hotel.town -> "city", "where", "located in";
          member.joined_on and membership.start_date -> "joined", "start date", "since when";
          driver.points and race_result.score -> "points", "score".
Column names often differ although the meaning is the same; go through every pair of related
tables and compare their non-key columns. Do not list columns of the same table.

For each one give "word" (the single most natural word or short phrase) and "columns": 2 to 4
columns as "table.column", at most one per table.

Return JSON only: {{"words": [{{"word": "...", "columns": ["t1.c", "t2.c"]}}]}}
Use an empty list if there is nothing."""


def _path(name):
    return CACHE / f"related_{name}.json"


def export(names):
    from base_intents import load_database
    from pipeline import schema_text
    jobs = {}
    for n in names:
        if not _path(n).exists():
            schema, fks = schema_text(load_database(n))
            jobs[n] = PROMPT.format(db=n, schema=schema, fks=fks)
    print(OL.export(TASK, jobs), "new jobs")


def ingest(names):
    from base_intents import load_database
    A = OL.collect(TASK)
    for n in names:
        if n not in A:
            continue
        db = load_database(n)
        keys = {k for fk in db.foreign_keys for k in fk}
        out, seen = [], set()
        for g in (A[n] or {}).get("words", []):
            cols = list(dict.fromkeys(str(c).lower() for c in g.get("columns", [])))
            cols = [c for c in cols if c in db.columns and c not in keys]
            word = re.sub(r"\s+", " ", str(g.get("word", "")).strip().lower())
            if not word or not 2 <= len(cols) <= MAX_MEMBERS or len({c.split(".")[0] for c in cols}) < len(cols):
                continue
            if tuple(sorted(cols)) in seen:
                continue
            seen.add(tuple(sorted(cols)))
            out.append(dict(word=word, members=sorted(cols)))
        json.dump(out, open(_path(n), "w"), indent=1)
        print(f"{n:40s} {len(out)} words")


def load(name):
    """[{word, members}]; empty when the step was not run for this database."""
    return json.load(open(_path(name))) if _path(name).exists() else []


if __name__ == "__main__":
    OL.unbundle(TASK)
    {"export": export, "ingest": ingest}[sys.argv[1]](sys.argv[2:])
