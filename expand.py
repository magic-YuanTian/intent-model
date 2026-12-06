"""Atom-driven catalogue expansion.

The template-driven catalogue (pipeline.py) leaves many base intents with few or no example
questions. Here the generation is driven by the base intents themselves: every atom must end up
with at least MIN_EXAMPLES questions whose SQL really contains it (checked by decomposing the
generated SQL, and by executing it).

    python expand.py concert_singer pets_1
"""
from __future__ import annotations

import json
import random
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

from base_intents import enumerate_base_intents, load_database
from pipeline import LLM_MODEL, build, schema_text, signature
from vector_index import CACHE, _json, chat

MIN_EXAMPLES = 6
PER_CALL = 12
ROUNDS = 3

ROLE = {
    "select": "show the column {c} in the output (plain, not aggregated)",
    "filter": "restrict rows with a condition on the column {c}",
    "group": "group the results by the column {c}",
    "order": "sort or rank by the column {c} (plain, not aggregated)",
    "count": "count the rows of table {c} with COUNT(*)",
}

PROMPT = """You are preparing a catalogue of questions that users may ask about a database.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Each requirement below names one thing a query must do. For each requirement write {m} DIFFERENT
SQLite queries that satisfy it, and for each query the question a real user would ask to get it.
Make the queries differ in shape: one should be simple, the others should combine the requirement
with other things users commonly do (another condition, a join to a related table, grouping,
ordering with a limit, a nested query, counting). Do not add anything to a query that the question
does not ask for. Users do not know table or column names, so questions must use everyday words.
Use values from the samples.

Requirements:
{reqs}

Return JSON only: {{"items": [{{"r": <requirement number>, "sql": "...", "question": "..."}}]}}"""


def requirement(atom: tuple) -> str:
    kind = atom[0]
    if kind == "agg":
        return f"compute {atom[1].upper()}({atom[2]})"
    if kind == "join":
        return f"join on {atom[1]} = {atom[2]}"
    return ROLE[kind].format(c=atom[1])


def expand(name: str, min_examples: int = MIN_EXAMPLES) -> list[dict]:
    path = CACHE / f"catalogue2_{name}.json"
    if path.exists():
        return json.load(open(path))
    db = load_database(name)
    atoms = [a for a in enumerate_base_intents(db) if a[0] != "value"]
    schema, fks = schema_text(db)
    cat = [dict(c, source="template") for c in build(name)]
    seen = {(c["sql"], c["question"]) for c in cat}
    con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "ignore")
    rng = random.Random(0)

    def one(chunk: list[tuple]) -> list[tuple]:
        reqs = "\n".join(f"{i}. {requirement(a)}" for i, a in enumerate(chunk))
        try:
            reply = chat(PROMPT.format(db=name, schema=schema, fks=fks, m=3, reqs=reqs),
                         model=LLM_MODEL, max_tokens=8000)
            return [(chunk[int(x["r"])], x) for x in _json(reply).get("items", [])
                    if str(x.get("r", "")).lstrip("-").isdigit() and 0 <= int(x["r"]) < len(chunk)]
        except Exception as e:
            print(f"  batch failed: {type(e).__name__}", file=sys.stderr)
            return []

    for rnd in range(ROUNDS):
        have = {a: 0 for a in atoms}
        for c in cat:
            for a in c["atoms"]:
                if tuple(a) in have:
                    have[tuple(a)] += 1
        todo = [a for a in atoms if have[a] < min_examples]
        if not todo:
            break
        rng.shuffle(todo)
        chunks = [todo[i:i + PER_CALL] for i in range(0, len(todo), PER_CALL)]
        with ThreadPoolExecutor(8) as pool:
            raw = [x for items in pool.map(one, chunks) for x in items]
        n_bad = n_off = n_new = 0
        for want, x in raw:
            sql, q = str(x.get("sql", "")).strip(), str(x.get("question", "")).strip()
            if not sql or not q or (sql, q) in seen:
                continue
            seen.add((sql, q))
            try:
                con.execute(sql).fetchmany(1)
                got, ops = signature(sql, db)
            except Exception:
                n_bad += 1
                continue
            if not got:
                continue
            n_off += want not in got           # kept anyway: the SQL is valid and labelled by its own atoms
            n_new += 1
            cat.append({"sql": sql, "question": q, "template": None, "source": "atom",
                        "atoms": sorted(map(list, got)), "ops": sorted(ops)})
        print(f"{name} round {rnd}: {len(todo)} atoms under {min_examples} examples, "
              f"+{n_new} questions, {n_bad} rejected, {n_off} missed their requirement")
    json.dump(cat, open(path, "w"), indent=1)
    return cat


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        c = expand(nm)
        print(nm, len(c))
