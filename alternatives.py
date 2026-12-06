"""Offline ambiguity annotation of a catalogue (LLM, once per database).

Every catalogue question was written for ONE SQL query. Here the LLM is asked, question by
question, whether the schema offers another equally reasonable reading of the same words
(another column or table the user could just as well mean). The alternative SQL is executed and
decomposed like any other, so an ambiguity is stored as: question -> several intents.

The result is the supervision for an ambiguity probe: the vector DB then knows not only what each
stored question means, but also which stored questions are ambiguous on this database, and between
which base intents.

    python alternatives.py <database> ...
"""
from __future__ import annotations

import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

import styled
from base_intents import load_database
from pipeline import LLM_MODEL, schema_text, signature
from vector_index import CACHE, _json, chat

PER_CALL = 15

PROMPT = """A user who CANNOT see the schema asked each question below about this database. The SQL
next to it is one valid reading of the question.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

For each question decide whether this schema offers ANOTHER reading that is just as reasonable:
a different column or table that the user's own words could equally well refer to, because the
schema has two things that mean (nearly) the same to someone who does not know it. Rules:
- Judge by the wording of the question, not by the SQL. If the wording clearly points to one
  column, there is no alternative.
- Do not report rewrites of the same reading (other join order, IN vs JOIN, aliases).
- Do not invent far-fetched readings. Most questions have no alternative.
For each ambiguous question give the full alternative SQL (SQLite), one per alternative reading.

Questions:
{items}

Return JSON only: {{"items": [{{"i": <question number>, "alternatives": ["<sql>", ...]}}]}}
Include only the ambiguous questions; return {{"items": []}} if there are none."""


def annotate(name: str) -> list[dict]:
    """The styled catalogue of a database, each item extended with 'alt': list of alternative atom lists."""
    path = CACHE / f"alternatives_{name}.json"
    if path.exists():
        return json.load(open(path))
    db = load_database(name)
    cat = styled.build(name)
    schema, fks = schema_text(db)

    def one(start: int) -> list[dict]:
        items = "\n".join(f"{start + i}. {c['question']}\n   SQL: {c['sql']}"
                          for i, c in enumerate(cat[start:start + PER_CALL]))
        try:
            reply = chat(PROMPT.format(db=name, schema=schema, fks=fks, items=items),
                         model=LLM_MODEL, max_tokens=4000)
            return _json(reply).get("items", [])
        except Exception as e:
            print(f"  batch {start} failed: {type(e).__name__}", file=sys.stderr)
            return []

    with ThreadPoolExecutor(8) as pool:
        raw = [x for items in pool.map(one, range(0, len(cat), PER_CALL)) for x in items]
    con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "ignore")
    out = [dict(c, alt=[], alt_sql=[]) for c in cat]
    n_bad = n_same = 0
    for x in raw:
        try:
            i = int(x["i"])
            item = out[i]
        except Exception:
            continue
        base = (frozenset(tuple(a) for a in item["atoms"]), frozenset(item["ops"]))
        for sql in x.get("alternatives") or []:
            try:
                con.execute(sql).fetchmany(1)
                atoms, ops = signature(sql, db)
            except Exception:
                n_bad += 1
                continue
            if (atoms, ops) == base or not atoms:
                n_same += 1                      # a rewrite of the same reading, not an alternative
                continue
            item["alt"].append(sorted(map(list, atoms)))
            item["alt_sql"].append(sql)
    n_amb = sum(bool(c["alt"]) for c in out)
    print(f"{name}: {len(out)} questions, {n_amb} marked ambiguous ({n_amb / len(out):.1%}); "
          f"{n_bad} alternatives rejected (do not execute), {n_same} were the same intent")
    json.dump(out, open(path, "w"), indent=1)
    return out


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        annotate(nm)
