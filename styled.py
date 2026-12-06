"""Template-driven catalogue with real exemplars.

pipeline.py gave the LLM bare SQL templates, so its questions did not sound like real users and
it had to guess what each template means. Here each template travels with real (question, SQL)
pairs from Spider TRAIN (other databases), so the LLM transfers both the meaning and the wording.

    python styled.py concert_singer pets_1
"""
from __future__ import annotations

import collections
import json
import random
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

from base_intents import SPIDER, load_database
from pipeline import LLM_MODEL, schema_text, signature, template_of
from vector_index import CACHE, _json, chat

N_TEMPLATES = 400
PER_CALL = 8
PER_TEMPLATE = 4

PROMPT = """You are preparing a catalogue of questions that users may ask about a database.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Below are query patterns. Each is shown with real examples from OTHER databases: a user question
and the SQL that answers it. For each pattern write up to {m} new (question, SQL) pairs for THIS
database that have exactly the same SQL structure as the examples. Use different tables and
columns in each pair, and spread your choices over the whole schema. Word the questions the way
the example questions are worded: same style, same level of detail, everyday words instead of
column names. Use values from the samples. Skip a pattern if it does not fit this database.

{patterns}

Return JSON only: {{"items": [{{"p": <pattern number>, "sql": "...", "question": "..."}}]}}"""


def mine(n: int = N_TEMPLATES) -> list[dict]:
    path = CACHE / "templates_ex2.json"
    if path.exists():
        return json.load(open(path))[:n]
    groups = collections.defaultdict(list)
    for r in json.load(open(SPIDER / "train_spider.json")):
        try:
            groups[template_of(r["query"])].append((r["question"], r["query"], r["db_id"]))
        except Exception:
            pass
    rng = random.Random(0)
    out = []
    for t, ex in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        by_db = {}
        for q, s, d in rng.sample(ex, len(ex)):
            by_db.setdefault(d, (q, s, d))                    # exemplars from different databases
        out.append({"template": t, "n": len(ex), "examples": list(by_db.values())[:4]})
    json.dump(out, open(path, "w"), indent=1)
    return out[:n]


def build(name: str, tag: str = "catalogue3", lo: int = 0, hi: int = N_TEMPLATES,
          per: int = PER_TEMPLATE, temperature: float = 0, hint: str = "") -> list[dict]:
    path = CACHE / f"{tag}_{name}.json"
    if path.exists():
        return json.load(open(path))
    db = load_database(name)
    temps = mine(hi)[lo:]
    schema, fks = schema_text(db)

    def one(start: int) -> list[dict]:
        blocks = []
        for i, t in enumerate(temps[start:start + PER_CALL]):
            ex = "\n".join(f"  Q: {q}\n  SQL: {s}" for q, s, d in [e for e in t["examples"] if e[2] != name][:3])
            blocks.append(f"Pattern {lo + start + i}:\n{ex}")
        try:
            reply = chat(PROMPT.format(db=name, schema=schema, fks=fks, m=per,
                                       patterns="\n\n".join(blocks)) + hint, model=LLM_MODEL,
                         max_tokens=8000, temperature=temperature)
            return _json(reply).get("items", [])
        except Exception as e:
            print(f"  batch {start} failed: {type(e).__name__}", file=sys.stderr)
            return []

    with ThreadPoolExecutor(8) as pool:
        raw = [x for items in pool.map(one, range(0, len(temps), PER_CALL)) for x in items]
    con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "ignore")
    import time
    clock = [0.0]
    con.set_progress_handler(lambda: int(time.time() - clock[0] > 2.0), 10000)   # abort queries over 2 s
    out, seen, n_bad = [], set(), 0
    for x in raw:
        sql, q = str(x.get("sql", "")).strip(), str(x.get("question", "")).strip()
        if not sql or not q or (sql, q) in seen:
            continue
        seen.add((sql, q))
        try:
            clock[0] = time.time()
            con.execute(sql).fetchmany(1)
            atoms, ops = signature(sql, db)
        except Exception:
            n_bad += 1
            continue
        if atoms:
            out.append({"sql": sql, "question": q, "template": x.get("p"), "source": "styled",
                        "atoms": sorted(map(list, atoms)), "ops": sorted(ops)})
    print(f"{name}: generated {len(raw)}, kept {len(out)}, rejected {n_bad}")
    json.dump(out, open(path, "w"), indent=1)
    return out


HINT = ("\n\nThis is a second pass: the obvious questions are already covered. Prefer tables, columns and "
        "column combinations that are less obvious, and vary the wording of the questions.")


def more(name: str) -> list[dict]:
    """Second round: rarer patterns, and a diversified second pass over the common ones."""
    a = build(name, "catalogue4a", lo=N_TEMPLATES, hi=1200, per=3)
    b = build(name, "catalogue4b", per=4, temperature=0.9, hint=HINT)
    return a + b


def full(name: str) -> list[dict]:
    seen, out = set(), []
    for c in build(name) + more(name):
        if (c["sql"], c["question"]) not in seen:
            seen.add((c["sql"], c["question"]))
            out.append(c)
    return out


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        build(nm)
