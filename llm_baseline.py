"""LLM baselines for intent prediction, scored exactly like the embedding pipeline.

  direct : the LLM reads the whole schema and the question and writes SQL; the SQL is decomposed
           into canonical atoms. One LLM call per question, prompt grows with the schema.
  rerank : (see rerank mode in two_stage.py) the LLM only sees the top-k candidates of the retriever.

    python llm_baseline.py direct gpt-5.4-mini
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from base_intents import SPIDER, load_database
from canon import canonical, canonical_space, column_classes
from base_intents import enumerate_base_intents
from coverage import decompose
from pipeline import schema_text
from vector_index import CACHE, chat

PROMPT = """Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Write one SQLite query that answers the question. Return only the SQL, no explanation.

Question: {q}"""


def direct(model: str) -> list[dict]:
    path = CACHE / f"llm_direct_{model}.json"
    if path.exists():
        return json.load(open(path))
    names = json.load(open(CACHE / "splits.json"))["dev"]
    rows = [r for r in json.load(open(SPIDER / "dev.json")) if r["db_id"] in names]
    dbs = {n: load_database(n) for n in names}
    text = {n: schema_text(dbs[n]) for n in names}

    def one(r):
        s, f = text[r["db_id"]]
        try:
            out = chat(PROMPT.format(db=r["db_id"], schema=s, fks=f, q=r["question"]), model=model, max_tokens=2000)
        except Exception as e:
            out = ""
        out = out.strip()
        if out.startswith("```"):
            out = out.strip("`").removeprefix("sql").strip()
        return out

    with ThreadPoolExecutor(12) as pool:
        preds = list(pool.map(one, rows))
    out = [dict(db=r["db_id"], q=r["question"], sql=r["query"], pred_sql=p) for r, p in zip(rows, preds)]
    json.dump(out, open(path, "w"), indent=1)
    return out


def score(rows: list[dict]) -> None:
    dbs, cls, space = {}, {}, {}
    n = ex = tp = fp = fn = bad = 0
    for r in rows:
        d = r["db"]
        if d not in dbs:
            dbs[d] = load_database(d); cls[d] = column_classes(dbs[d])
            space[d] = set(canonical_space([a for a in enumerate_base_intents(dbs[d]) if a[0] != "value"], cls[d]))
        try:
            at, ops, _ = decompose(r["sql"], dbs[d])
            gold = canonical(at, ops, cls[d]) & space[d]
        except Exception:
            continue
        if not gold:
            continue
        try:
            at, ops, _ = decompose(r["pred_sql"], dbs[d])
            pred = canonical(at, ops, cls[d]) & space[d]
        except Exception:
            pred = frozenset(); bad += 1
        n += 1; ex += pred == gold
        tp += len(pred & gold); fp += len(pred - gold); fn += len(gold - pred)
        r["exact"] = pred == gold
    p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    print(f"n={n} exact {ex / n:.1%}  atom P {p:.1%} R {rc:.1%} F1 {2 * p * rc / (p + rc):.1%}  (unparsable predictions: {bad})")


if __name__ == "__main__":
    mode, model = sys.argv[1], sys.argv[2]
    rows = direct(model)
    print(model, end=": ")
    score(rows)
