"""Audit of our false positives: are they real ambiguities the benchmark does not label?

AmbiQT labels a question ambiguous only when it touches the column the benchmark doubled; the
original Spider databases have look-alike columns of their own. For each dev question that we flag
and the benchmark calls clear, an LLM judge sees the schema, the question, the gold SQL and the
group that fired, and says whether reading the question with another member of the group would be
an equally reasonable interpretation.

    python audit_fp.py ambiqt-dev|ambrosia-dev
"""
from __future__ import annotations

import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import unified as U
from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE, _json, chat

PROMPT = """Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

A user who cannot see the schema asks:
"{q}"

Reference SQL chosen by the dataset authors:
{sql}

These schema elements might all be what the user's wording refers to: {members}

Judge strictly, as a careful data analyst would:
- "ambiguous": the wording really leaves open which of these elements is meant; an analyst could
  defensibly write the query with another element than the reference SQL uses, and get a different answer.
- "clear": the wording (or a value it quotes, or plain common sense) points to one element; using
  another would be a mistake.
- "unrelated": the question is not about these elements at all.

Return JSON only: {{"verdict": "ambiguous" | "clear" | "unrelated", "why": "<one sentence>"}}"""


def main(split: str):
    res = json.load(open(CACHE / "unified_result.json"))
    tau, alpha, t = res["tau"], res["alpha"], res["threshold"]
    F = U.features(split)
    gold = {(r["db"], r["q"]): "" for r in U.SPLITS[split]()}
    if split.startswith("ambiqt"):
        import pickle
        D = pickle.load(open(CACHE / "amb_dump_dev.pkl", "rb"))
        for v in D["variants"]:
            for q, sql in v["qs"]:
                gold[(v["name"], q)] = sql
    else:
        import ambrosia
        for r in ambrosia.test_rows(split="few_shot_examples"):
            gold[(r["db"], r["question"])] = r["gold_first"]
    items = []
    for f in F:
        gs = U.group_scores(f, tau, alpha)
        if f["label"] or not gs or max(gs) < t or f["kind"] == "disambiguated":
            continue
        items.append((f, f["groups"][int(np.argmax(gs))]))
    schemas = {}

    def judge(it):
        f, g = it
        if f["db"] not in schemas:
            schemas[f["db"]] = schema_text(load_database(f["db"]))
        s, fk = schemas[f["db"]]
        try:
            out = _json(chat(PROMPT.format(db=f["db"], schema=s, fks=fk, q=f["q"], sql=gold.get((f["db"], f["q"]), "(not available)"),
                                           members=", ".join(g["members"])), model="gpt-5.4", max_tokens=1500))
            return dict(db=f["db"], q=f["q"], members=g["members"], source=g["source"], verdict=out.get("verdict"), why=out.get("why"))
        except Exception:
            return dict(db=f["db"], q=f["q"], members=g["members"], source=g["source"], verdict=None, why="")

    with ThreadPoolExecutor(12) as ex:
        out = list(ex.map(judge, items))
    json.dump(out, open(CACHE / f"audit_fp_{split}.json", "w"), indent=1)
    c = collections.Counter(o["verdict"] for o in out)
    n_clear = sum(1 for f in F if not f["label"] and f["kind"] != "disambiguated")
    print(f"{split}: {len(out)} false positives among {n_clear} questions labelled clear; judge: {dict(c)}")
    for v in ("ambiguous", "clear"):
        for o in [o for o in out if o["verdict"] == v][:4]:
            print(f"   [{v}] {o['q'][:90]} | {o['members']} | {o['why'][:140]}")


if __name__ == "__main__":
    main(sys.argv[1])
