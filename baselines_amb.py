"""LLM baselines for ambiguity detection, run on exactly the questions our method is scored on.

  direct     : the LLM sees schema + question and answers ambiguous yes/no (one call).
  interpret  : the LLM lists every reasonable SQL reading (AMBROSIA-style); ambiguous if the
               readings differ in their base intents. Score = number of distinct readings.
  sample     : N SQL samples at temperature 1 (gpt-5.4-mini); readings are clustered by their
               base intents (canonical atoms + operators) and the score is the entropy over
               clusters, the discrete form of semantic entropy (Kuhn et al., ICLR 2023).
               Clustering by execution result is not usable here: the two synonym columns hold
               identical data, so every reading returns the same rows.

    python baselines_amb.py <method> <split> [model]
"""
from __future__ import annotations

import collections
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from ambiqt import ROOT, SPIDER
from base_intents import load_database
from canon import canonical, column_classes
from coverage import decompose
from pipeline import schema_text
from vector_index import CACHE, _json, chat

N_SAMPLES = 10

DIRECT = """Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

A user who cannot see this schema asks:
"{q}"

Is the question ambiguous on this schema, i.e. are there two or more different columns or tables
that the user's words could equally well refer to, giving different valid SQL queries?
Return JSON only: {{"ambiguous": true or false}}"""

INTERPRET = """Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

A user who cannot see this schema asks:
"{q}"

List every reasonable interpretation of the question on this schema as a separate SQLite query.
If the question has only one reasonable interpretation, return exactly one query. Do not list
queries that are only rewrites of the same interpretation.
Return JSON only: {{"queries": ["...", "..."]}}"""

VERBAL = """Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

A user who cannot see this schema asks:
"{q}"

How ambiguous is this question on this schema? Rate it from 0.0 (only one reasonable SQL
interpretation) to 1.0 (clearly several different reasonable SQL interpretations).
Output only a single number."""

WRITE = """Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Write one SQLite query that answers the question. Return only the SQL.

Question: {q}"""


def items(split: str) -> list[dict]:
    """All questions scored for a split: variant questions (labelled) + disambiguated rewrites (clear)."""
    if split == "tables":
        import ambiqt2
        mods = json.load(open(ROOT / ambiqt2.OUT))
        qs = collections.defaultdict(list)
        for r in json.load(open(SPIDER / "dev.json")):
            qs[r["db_id"]].append((r["question"], r["query"]))
        out = []
        for m in mods:
            db = load_database(m["db"])
            for q, sql in qs[m["db"]]:
                try:
                    amb = ambiqt2.is_ambiguous(m, decompose(sql, db)[0])
                except Exception:
                    continue
                out.append(dict(db=m["name"], q=q, label=amb, kind=m["kind"]))
        return out
    if split == "ambrosia":
        import ambrosia
        return [dict(db=r["db"], q=r["question"], label=r["label"], kind=r["db_config"]) for r in ambrosia.test_rows()]
    mods = json.load(open(ROOT / ("modifications.json" if split == "dev" else "modifications_heldout.json")))
    qs = collections.defaultdict(list)
    for r in json.load(open(SPIDER / "dev.json")):
        qs[r["db_id"]].append((r["question"], r["query"]))
    out = []
    for m in mods:
        db = load_database(m["db"])
        target = f"{m['table']}.{m['column']}"
        for q, sql in qs[m["db"]]:
            try:
                amb = any(a[0] != "join" and a[-1] == target for a in decompose(sql, db)[0])
            except Exception:
                continue
            out.append(dict(db=m["name"], q=q, label=amb, kind="original"))
    for r in json.load(open(CACHE / f"disamb_{split}.json")):
        out.append(dict(db=r["db"], q=r["q"], label=False, kind="disambiguated"))
    return out


_DB: dict = {}


def signature(sql: str, name: str):
    if name not in _DB:
        db = load_database(name)
        _DB[name] = (db, column_classes(db))
    db, cls = _DB[name]
    try:
        at, ops, _ = decompose(sql, db)
        return tuple(sorted(map(str, canonical(at, ops, cls)))), tuple(sorted(ops - {"cmp", "and"}))
    except Exception:
        return None


def clean_sql(s: str) -> str:
    s = s.strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", s, re.S)
    return (m.group(1) if m else s).strip()


def run(method: str, split: str, model: str) -> list[dict]:
    path = CACHE / f"bl_{method}_{model}_{split}.json"
    rows = items(split)
    done = json.load(open(path)) if path.exists() else {}
    schemas = {}
    for r in rows:
        if r["db"] not in schemas:
            schemas[r["db"]] = schema_text(load_database(r["db"]))

    def ask(r):
        key = f"{r['db']}|{r['q']}"
        if key in done:
            return key, done[key]
        s, f = schemas[r["db"]]
        try:
            if method == "direct":
                out = bool(_json(chat(DIRECT.format(db=r["db"], schema=s, fks=f, q=r["q"]), model=model, max_tokens=1500)).get("ambiguous"))
            elif method == "verbal":
                vals = []
                for _ in range(3):
                    m = re.search(r"[01](?:\.\d+)?", chat(VERBAL.format(db=r["db"], schema=s, fks=f, q=r["q"]),
                                                          model=model, temperature=1.0, max_tokens=20))
                    if m:
                        vals.append(float(m.group(0)))
                out = sum(vals) / len(vals) if vals else None
            elif method == "interpret":
                out = [str(x) for x in _json(chat(INTERPRET.format(db=r["db"], schema=s, fks=f, q=r["q"]), model=model, max_tokens=3000)).get("queries", [])]
            else:
                out = [clean_sql(chat(WRITE.format(db=r["db"], schema=s, fks=f, q=r["q"]), model=model, temperature=1.0, max_tokens=800))
                       for _ in range(N_SAMPLES)]
        except Exception:
            out = None
        return key, out

    with ThreadPoolExecutor(16) as pool:
        for k, v in pool.map(ask, rows):
            if v is not None:
                done[k] = v
    json.dump(done, open(path, "w"))
    for r in rows:
        v = done.get(f"{r['db']}|{r['q']}")
        if method == "direct":
            r["score"] = float(bool(v))
        elif method == "verbal":
            r["score"] = float(v) if v is not None else 0.0
        elif v is None:
            r["score"] = 0.0
        else:
            sigs = [signature(x, r["db"]) for x in v]
            sigs = [x for x in sigs if x is not None]
            if method == "interpret":
                r["score"] = float(len(set(sigs)))
            else:
                c = collections.Counter(sigs)
                n = sum(c.values())
                r["score"] = -sum(k / n * math.log(k / n) for k in c.values()) if n else 0.0
    json.dump(rows, open(CACHE / f"bl_rows_{method}_{model}_{split}.json", "w"))
    return rows


if __name__ == "__main__":
    method, split = sys.argv[1], sys.argv[2]
    model = sys.argv[3] if len(sys.argv) > 3 else ("gpt-5.4-mini" if method == "sample" else "gpt-5.4")
    rows = run(method, split, model)
    print(method, model, split, len(rows), "items,", sum(r["label"] for r in rows), "ambiguous")
