"""Retrieve-then-rerank with an LLM as the second stage.

Stage 1 (embedding pipeline) ranks all base intents of the database; only the top-k are shown to
the LLM, which picks the ones the question asks for. The prompt size depends on k, not on the size
of the database or of the vector DB.

    python two_stage.py gpt-5.4-mini 20
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from base_intents import load_database
from vector_index import CACHE, _json, chat

PHRASE = {"select": "show {c}", "filter": "condition on {c}", "group": "one result per {c}",
          "order": "sort by {c}", "extreme": "the highest/lowest {c} (max, min, top-N by it)"}

PROMPT = """A user asked a question about the database "{db}". Below are candidate building blocks of
the answer, each one thing the query may do. Choose exactly the blocks the question asks for.

Notes:
- "show X" = X is an output column. "condition on X" = rows are restricted by X.
- "one result per X" = grouping. "count rows" = the answer counts rows (how many ...).
- Columns that only connect two tables are not building blocks: do not choose them for that reason.
- Choose a block only if the question needs it; most questions need 1 to 4 blocks.

Question: {q}

Candidates:
{cands}

Return JSON only: {{"chosen": [<candidate numbers>]}}"""


def describe(atom, db) -> str:
    kind = atom[0]
    if kind == "count":
        return "count rows"
    if kind == "table":
        return f"the rows counted are those of table {atom[1]}"
    col = atom[-1]
    if col.endswith(".*"):
        return f"one result per row of table {col[:-2]}"
    c = db.columns.get(col)
    name = f"{col}" + (f" (e.g. {', '.join(str(v)[:20] for v in c.samples[:3])})" if c else "")
    if kind == "agg":
        return {"count": "number of (distinct) ", "sum": "total of ", "avg": "average of "}[atom[1]] + name
    return PHRASE[kind].format(c=name)


def run(model: str, k: int) -> None:
    path = CACHE / f"llm_rerank_{model}_{k}.json"
    D = pickle.load(open(CACHE / "dev_dump_full.pkl", "rb"))
    jobs = []
    for d in D:
        db = load_database(d["name"])
        for i in np.flatnonzero(d["G"].any(1)):
            top = np.argsort(-d["P"][i])[:k]
            top = sorted(top, key=lambda j: (d["atoms"][j][-1], d["atoms"][j][0]))     # grouped by column, rank hidden
            cands = "\n".join(f"{n}. {describe(tuple(d['atoms'][j]), db)}" for n, j in enumerate(top))
            jobs.append((d["name"], int(i), [int(j) for j in top],
                         PROMPT.format(db=d["name"], q=d["gold"][i][0], cands=cands)))
    if path.exists():
        chosen = json.load(open(path))
    else:
        def one(job):
            try:
                out = _json(chat(job[3], model=model, max_tokens=1500)).get("chosen", [])
                return [job[2][int(x)] for x in out if str(x).isdigit() and int(x) < len(job[2])]
            except Exception:
                return []
        with ThreadPoolExecutor(12) as pool:
            chosen = list(pool.map(one, jobs))
        json.dump(chosen, open(path, "w"))
    byname = {d["name"]: d for d in D}
    n = ex = tp = fp = fn = cover = 0
    for (name, i, top, _), ch in zip(jobs, chosen):
        g = set(np.flatnonzero(byname[name]["G"][i]).tolist())
        p = set(ch)
        n += 1; ex += p == g; cover += g <= set(top)
        tp += len(p & g); fp += len(p - g); fn += len(g - p)
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    print(f"{model} rerank of top-{k}: n={n} exact {ex / n:.1%}  atom P {pr:.1%} R {rc:.1%} F1 {2 * pr * rc / (pr + rc):.1%}  "
          f"(all gold atoms among the candidates: {cover / n:.1%})")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
