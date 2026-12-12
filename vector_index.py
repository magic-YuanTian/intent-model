"""Describe every base intent in natural language (LLM), embed it, and test retrieval.

    python vector_index.py concert_singer pets_1 ...

For each database: one LLM call per table writes how a user would refer to each column in each
role. Aggregate, count, value and join atoms are phrased from those pieces. All descriptions are
embedded once and cached. Evaluation: for every gold question, are the gold atoms among the
top-k base intents by cosine similarity?
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:                                              # embedding helper of the early experiments; not needed by the detector
    sys.path.insert(0, "/home/yuan/research")
    from utils import embeddings as E  # noqa: E402
except Exception:
    E = None


def chat(*_, **__):
    """The LLM gateway is gone (403 since 2026-11-25).  Offline LLM steps run through build_db.py /
    offline_llm.py with subagents; any direct call lands here and fails without a request."""
    raise RuntimeError("LLM gateway is disabled in this project; use build_db.py (offline-llm skill)")

from base_intents import SPIDER, Database, enumerate_base_intents, load_database  # noqa: E402
from coverage import decompose  # noqa: E402

CACHE = Path(__file__).parent / ".cache"
CACHE.mkdir(exist_ok=True)
LLM_MODEL = "gpt-5.4-mini"

PROMPT = """You are documenting a database so that user questions can be matched to it.

Database: {db}
Table: {table}
Columns (name, type, example values):
{columns}

Return JSON only, with this shape:
{{"entity": "<singular noun for one row>", "plural": "<plural noun>",
  "columns": {{"<column name>": {{
      "concept": "<short noun phrase for what the column holds, in everyday words>",
      "select": "<fragment of a user question that asks to see this column>",
      "filter": "<fragment of a user question that restricts rows by this column>",
      "group": "<fragment that asks for results broken down by this column>",
      "order": "<fragment that asks to sort or rank by this column>"}}}}}}

Rules: write the way a non-technical user speaks, never mention SQL, table or column names
unless a user would say them. Keep each fragment under 12 words. Include every column."""


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0))


def describe_table(db: Database, table: str) -> dict:
    path = CACHE / f"desc_{db.name}_{table}.json"
    if path.exists():
        return json.load(open(path))
    cols = [c for c in db.columns.values() if c.table == table]
    lines = "\n".join(f"- {c.name} ({c.type}): {c.samples[:4]}" for c in cols)
    out = _json(chat(PROMPT.format(db=db.name, table=table, columns=lines), model=LLM_MODEL))
    out["columns"] = {k.lower(): v for k, v in out["columns"].items()}
    json.dump(out, open(path, "w"), indent=1)
    return out


AGG_WORD = {"sum": "total", "avg": "average", "min": "lowest", "max": "highest",
            "count": "number of different"}


def describe_atoms(db: Database, atoms: list[tuple]) -> dict[tuple, str]:
    with ThreadPoolExecutor(8) as pool:
        docs = dict(zip(db.tables, pool.map(lambda t: describe_table(db, t), db.tables)))
    text: dict[tuple, str] = {}
    for a in atoms:
        kind = a[0]
        if kind == "count":
            text[a] = f"how many {docs[a[1]]['plural']} there are"
            continue
        if kind == "join":
            t1, t2 = a[1].split(".")[0], a[2].split(".")[0]
            text[a] = f"{docs[t1]['plural']} together with their {docs[t2]['plural']}"
            continue
        table, col = a[-1 if kind == "agg" else 1].split(".")
        d, c = docs[table], docs[table]["columns"].get(col)
        if c is None:        # the LLM skipped a column: fall back to its name
            c = dict.fromkeys(("concept", "select", "filter", "group", "order"), col.replace("_", " "))
        if kind == "agg":
            text[a] = f"the {AGG_WORD[a[1]]} {c['concept']} of {d['plural']}"
        elif kind == "value":
            text[a] = f"{d['plural']} whose {c['concept']} is {a[2]}"
        else:
            text[a] = c[kind]
    return text


def embed(texts: list[str]) -> np.ndarray:
    """Embed with an on-disk cache keyed by the text."""
    path = CACHE / "embeddings.npz"
    store = dict(np.load(path, allow_pickle=False)) if path.exists() else {}
    key = lambda t: hashlib.sha1(t.encode()).hexdigest()
    todo = [t for t in dict.fromkeys(texts) if key(t) not in store]
    if todo:
        raise RuntimeError("LLM gateway is disabled in this project (403 since 2026-11-25); do not call it")
        client = E.make_openai_client(E.OPENAI_API_BASE, E.OPENAI_API_KEY, E.OPENAI_API_VERSION)
        for i in range(0, len(todo), 256):
            chunk = todo[i:i + 256]
            resp = client.embeddings.create(input=chunk, model=E.MODEL_NAME)
            for t, d in zip(chunk, resp.data):
                store[key(t)] = np.asarray(d.embedding, dtype=np.float32)
        np.savez(path, **store)
    return np.stack([store[key(t)] for t in texts])


def column_of(atom: tuple) -> str | None:
    return None if atom[0] in ("count", "join") else atom[2 if atom[0] == "agg" else 1]


def evaluate(names: list[str], ks=(5, 10, 20, 50)) -> None:
    gold_by_db = collections.defaultdict(list)
    for r in json.load(open(SPIDER / "dev.json")):
        if r["db_id"] in names:
            gold_by_db[r["db_id"]].append((r["question"], r["query"]))
    hit = {k: collections.Counter() for k in ks}       # per kind
    total = collections.Counter()
    col_hit, col_total, full = collections.Counter(), 0, collections.Counter()
    n_q = 0
    examples = []
    for name in names:
        db = load_database(name)
        atoms = enumerate_base_intents(db)
        text = describe_atoms(db, atoms)
        A = embed([text[a] for a in atoms])
        pos = {a: i for i, a in enumerate(atoms)}
        questions = gold_by_db[name]
        Q = embed([q for q, _ in questions])
        sims = Q @ A.T
        print(f"{name}: {len(atoms)} base intents, {len(questions)} questions")
        for (q, sql), s in zip(questions, sims):
            gold = {a for a in decompose(sql, db)[0] if a in pos}
            if not gold:
                continue
            n_q += 1
            order = np.argsort(-s)
            rank = {atoms[i]: r for r, i in enumerate(order)}
            gold_cols = {column_of(a) for a in gold} - {None}
            col_total += len(gold_cols)
            for a in gold:
                total[a[0]] += 1
            for k in ks:
                top = [atoms[i] for i in order[:k]]
                for a in gold:
                    hit[k][a[0]] += rank[a] < k
                col_hit[k] += len(gold_cols & {column_of(a) for a in top})
                full[k] += all(rank[a] < k for a in gold)
            if len(examples) < 2:
                examples.append((q, sql, [(text[atoms[i]], atoms[i], round(float(s[i]), 3)) for i in order[:8]],
                                 sorted((rank[a] + 1, a) for a in gold)))
    n_gold = sum(total.values())
    print(f"\n{n_q} questions, {n_gold} gold atoms ({n_gold / n_q:.1f} per question)")
    print(f"{'k':>4s} {'atom recall':>12s} {'column recall':>14s} {'all gold atoms in top-k':>24s}")
    for k in ks:
        print(f"{k:4d} {sum(hit[k].values()) / n_gold:12.1%} {col_hit[k] / col_total:14.1%} {full[k] / n_q:24.1%}")
    print("\natom recall by kind:")
    for kind, n in total.most_common():
        print(f"  {kind:7s} n={n:4d}  " + "  ".join(f"@{k}: {hit[k][kind] / n:5.1%}" for k in ks))
    for q, sql, top, gold in examples:
        print(f"\nQ: {q}\nSQL: {sql}\n  top base intents:")
        for t, a, s in top:
            print(f"    {s:.3f}  {t!r}  {a}")
        print("  gold atoms and their ranks:", gold)


if __name__ == "__main__":
    evaluate(sys.argv[1:] or ["concert_singer"])
