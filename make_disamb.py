"""Disambiguated control set.

For every ambiguous question of an AmbiQT-style variant, an LLM rewrites it minimally so that it
names exactly one of the two synonym columns, the way a user who knows that column would say it.
The rewritten question is clear on the variant database. A detector that only checks *which
column* a question touches, and ignores its wording, will wrongly flag these.

    python make_disamb.py dev|heldout
"""
from __future__ import annotations

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor

from ambiqt import ROOT, SPIDER
from base_intents import load_database
from coverage import decompose
from vector_index import CACHE, chat

MODEL = "gpt-5.4"

PROMPT = """A database table "{table}" has two columns that hold the same kind of information:
"{a}" and "{b}". The user question below refers to this information without saying which of the
two columns it means.

Rewrite the question with the smallest possible change so that it clearly refers to "{a}" and
cannot be read as "{b}": mention it the way a user who knows the column's name would, using the
words of the name. Keep everything else in the question exactly as it is.

Question: {q}

Return only the rewritten question."""


def labels(mods, split_qs):
    out = []
    for m in mods:
        db = load_database(m["db"])
        target = f"{m['table']}.{m['column']}"
        for q, sql in split_qs[m["db"]]:
            try:
                amb = any(a[0] != "join" and a[-1] == target for a in decompose(sql, db)[0])
            except Exception:
                continue
            if amb:
                out.append((m, q, sql))
    return out


def make(split: str) -> list[dict]:
    path = CACHE / f"disamb_{split}.json"
    if path.exists():
        return json.load(open(path))
    mods = json.load(open(ROOT / ("modifications.json" if split == "dev" else "modifications_heldout.json")))
    qs = {}
    for r in json.load(open(SPIDER / "dev.json")):
        qs.setdefault(r["db_id"], []).append((r["question"], r["query"]))
    jobs = labels(mods, qs)
    rng = random.Random(0)
    picks = [rng.randrange(2) for _ in jobs]

    def one(args):
        (m, q, sql), k = args
        a, b = m["synonyms"][k], m["synonyms"][1 - k]
        try:
            return chat(PROMPT.format(table=m["table"], a=a, b=b, q=q), model=MODEL, max_tokens=400).strip().strip('"')
        except Exception:
            return None

    with ThreadPoolExecutor(12) as pool:
        rewrites = list(pool.map(one, zip(jobs, picks)))
    out = [dict(db=m["name"], orig_db=m["db"], q_orig=q, q=r, sql=sql, column=f"{m['table']}.{m['synonyms'][k]}",
                other=f"{m['table']}.{m['synonyms'][1 - k]}")
           for (m, q, sql), k, r in zip(jobs, picks, rewrites) if r]
    json.dump(out, open(path, "w"), indent=1)
    print(f"{split}: {len(out)} rewritten of {len(jobs)} ambiguous questions")
    return out


if __name__ == "__main__":
    rows = make(sys.argv[1])
    for r in rows[:6]:
        print(f"- {r['q_orig']}\n  -> {r['q']}   [{r['column']}]")
