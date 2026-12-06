"""Vague concepts: question-dependent alternatives, found offline.

A look-alike column pair (confusable.py) is ambiguous whatever the question says. Many real
ambiguities are not like that: "when did it happen" is open between a year column and a month
column, "the supervisor" between a department head and a team leader. The ambiguity lives in the
user's word, not in the pair of columns.

Offline, once per database, an LLM lists such everyday concepts, the schema elements each could
refer to, and a few ways users phrase them. Online, the question is matched against those phrasings
by embedding similarity (no LLM call), and the ambiguity of a matched concept is the entropy over
its elements, lowered when the question names one of them explicitly.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from base_intents import Database, load_database
from pipeline import schema_text
from vector_index import CACHE, _json, chat, embed

MODEL = "gpt-5.4"

PROMPT = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

List the everyday words or phrases a user is likely to use that could refer to TWO OR MORE
different columns (or tables) of this database, so that a question using the word would leave
open which one is meant. Examples of the kind of thing we mean: "location" could mean a city
column or a street-address column; "when" could mean a year column or a date column;
"contact" could mean a phone column or an email column. Only list cases where each candidate is a
reasonable reading. Do not list key columns used only for joins.

For each concept give the phrase, the candidate columns as "table.column", and 4 short example
question fragments a user might write that use the concept without naming a specific column.

Return JSON only:
{{"concepts": [{{"phrase": "...", "columns": ["t.c", "t.c"], "examples": ["...", "...", "...", "..."]}}]}}
Return {{"concepts": []}} if there are none."""


def concepts(db: Database) -> list[dict]:
    path = CACHE / f"concepts_{db.name}.json"
    if path.exists():
        return json.load(open(path))
    schema, fks = schema_text(db)
    try:
        raw = _json(chat(PROMPT.format(db=db.name, schema=schema, fks=fks), model=MODEL, max_tokens=6000)).get("concepts", [])
    except Exception as e:
        print(f"  concepts for {db.name} failed: {type(e).__name__}", file=sys.stderr)
        raw = []
    out = []
    for c in raw:
        cols = []
        for x in c.get("columns", []):
            x = str(x).lower().strip()
            if x in db.columns:
                cols.append(x)
            elif x in db.tables:                         # a whole table: use its non-key text columns
                cols += [k for k, col in db.columns.items() if col.table == x and not col.numeric][:1]
        cols = list(dict.fromkeys(cols))
        ex = [str(e) for e in c.get("examples", []) if str(e).strip()]
        if len(cols) >= 2 and ex:
            out.append({"phrase": str(c.get("phrase", "")), "columns": cols, "examples": ex})
    json.dump(out, open(path, "w"), indent=1)
    return out


def concept_vectors(name: str):
    """(concepts, [n_examples_total, dim] example embeddings, owner index per example)."""
    cs = concepts(load_database(name))
    texts, owner = [], []
    for i, c in enumerate(cs):
        for t in [c["phrase"]] + c["examples"]:
            texts.append(t)
            owner.append(i)
    E = embed(texts) if texts else np.zeros((0, 3072), np.float32)
    return cs, E, np.array(owner, dtype=int)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    names = sys.argv[1:]
    with ThreadPoolExecutor(12) as pool:
        for n, cs in zip(names, pool.map(lambda n: concepts(load_database(n)), names)):
            print(n, len(cs), [(c["phrase"], c["columns"]) for c in cs[:3]])
