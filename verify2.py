"""Group strength, second version: question-centric and averaged over several judgments.

For every candidate group the LLM (1) writes the most natural question that uses one broader word
for the members, (2) says for each member whether that member alone would be a reasonable answer,
(3) rates how likely a careful analyst would have to ask the user which member is meant.
The rating is averaged over N independent judgments (temperature 1), which removes much of the
noise of a single call.  Cache: .cache/groups_verify2_<db>.json  (same format as groups.verified).

    python verify2.py <group of databases> [n]
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import groups as G
from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE, _json, chat

PROMPT = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Below are candidate GROUPS of schema elements (columns, or whole tables). We want to know, for each
group, whether a user's everyday wording could leave it open WHICH member they mean.

For each group do this:
 1. "question": write the single most natural question a real user might ask that refers to the
    members by ONE ordinary broader word and names none of them. If no ordinary word covers them
    (only catch-alls like "details", "information", "data", "record"), write "".
 2. "fits": for each member, true if returning that member ALONE would be a reasonable answer to
    your question.
 3. "strength": 0 to 1. How likely is it that a careful analyst, given your question, would have
    to ask the user which member they mean (or return all of them to be safe)?
      high (0.8-1.0): the members are the same kind of thing about the same entity and the word
                      covers each equally (two kinds of pay, two roles of staff, two dates of one
                      event, two places a thing is located, two names or codes of one thing)
      middle (0.4-0.7): the word leans to one member but the other is a fair reading
      low (0-0.3): different entities, a parent and its child, a thing and its attribute, members
                   that answer different questions, or no ordinary covering word

Groups:
{groups}

Return JSON only:
{{"groups": [{{"n": <group number>, "question": "...", "fits": [true, false], "strength": <0..1>}}]}}"""


def verify(name: str, n: int = 3) -> dict:
    path = CACHE / f"groups_verify2_{name}.json"
    done = json.load(open(path)) if path.exists() else {}
    gs = G.space(name)
    key = lambda g: "|".join(sorted(g["members"]))
    todo = [g for g in gs if len(done.get(key(g), {}).get("votes", [])) < n]
    if not todo:
        return done
    db = load_database(name)
    schema, fks = schema_text(db)
    lst = "\n".join(f"{i + 1}. {g['kind']}: {', '.join(g['members'])}" for i, g in enumerate(todo))
    prompt = PROMPT.format(db=name, schema=schema, fks=fks, groups=lst)

    def one(_):
        try:
            return _json(chat(prompt, model=G.MODEL, max_tokens=8000, temperature=1.0)).get("groups", [])
        except Exception:
            return []

    with ThreadPoolExecutor(n) as ex:
        runs = list(ex.map(one, range(n)))
    for raw in runs:
        for x in raw:
            try:
                g = todo[int(x["n"]) - 1]
                s = float(x.get("strength", 0))
            except Exception:
                continue
            if not str(x.get("question", "")).strip():
                s = 0.0
            e = done.setdefault(key(g), {"votes": [], "questions": []})
            e["votes"].append(s)
            e["questions"].append(str(x.get("question", "")))
    for e in done.values():
        if e.get("votes"):
            e["strength"] = float(np.mean(e["votes"]))
    json.dump(done, open(path, "w"), indent=1)
    return done


if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    names = G.names_of(sys.argv[1])
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda nm: verify(nm, n), names))
    print(len(names), "databases;", sum(len(r) for r in res), "groups judged")
