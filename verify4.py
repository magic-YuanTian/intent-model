"""Strength of an exclusive group from simulated answers (offline, LLM).

groups.verified and verify3 judge a group in the abstract. Here the judge sees the group's own
broader-word example questions (either_both.gen2) and says what careful analysts would actually
return for them when they cannot ask the user back:

    one member alone (which one), all members together, or something else.

    strength = min(1, 2 * (1 - largest share among the member-alone / all-together answers))
               * (1 - share of "something else")

Analysts split between readings -> strength near 1; everyone returns the same member, or everyone
returns all members together (first name / last name) -> 0.

    python verify4.py <group>          # test | fewshot | ambiqt-dev | ambiqt-heldout | ambiqt-tables
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import either_both as EB
import groups as G
from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE, _json, chat

PROMPT = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Each group below lists schema elements (columns, or whole tables) and a few user questions that
use a broader word instead of naming one of them. Imagine 10 careful analysts who each have to
answer these questions with one SQL query and CANNOT ask the user back. For each group say how
many of the 10 would answer

  - with member 1 alone, with member 2 alone, ... (one count per member, in the listed order):
    that member by itself is a complete, reasonable answer;
  - "all":   with all the members together, because the broader word naturally asks for the
             whole set (the members are pieces of one answer, or the user wants a full picture);
  - "other": with something else, because the questions are not really about these members.

Different analysts may pick different members: split the counts the way real people would split.
If one member is the obvious default, give it most of the counts. The counts sum to 10.

Groups:
{groups}

Return JSON only, one entry per group:
{{"groups": [{{"n": <group number>, "alone": [<count for member 1>, <count for member 2>, ...], "all": <count>, "other": <count>}}]}}"""


def strength(d: dict) -> float:
    c = [float(x) for x in d["alone"]] + [float(d["all"])]
    tot = sum(c) + float(d["other"])
    if tot <= 0 or sum(c) <= 0:
        return 0.0
    return min(1.0, 2 * (1 - max(c) / sum(c))) * (1 - float(d["other"]) / tot)


def judged(name: str) -> dict[str, dict]:
    """{group key: {"alone": [...], "all": n, "other": n, "strength": s}} for every group with examples."""
    path = CACHE / f"groups_verify4_{name}.json"
    done = json.load(open(path)) if path.exists() else {}
    key = lambda g: "|".join(sorted(g["members"]))
    ex = {key(c): [str(q) for q in c.get("either", []) if str(q).strip()][:4] for c in EB.gen2(name)}
    todo = [g for g in G.space(name) if key(g) not in done and ex.get(key(g))]
    if todo:
        db = load_database(name)
        schema, fks = schema_text(db)
        for lo in range(0, len(todo), 8):
            part = todo[lo:lo + 8]
            lst = "\n".join(f"{i + 1}. {g['kind']}: " + ", ".join(f"({j + 1}) {m}" for j, m in enumerate(g["members"]))
                            + "\n   questions: " + " | ".join(ex[key(g)]) for i, g in enumerate(part))
            try:
                raw = _json(chat(PROMPT.format(db=name, schema=schema, fks=fks, groups=lst), model=G.MODEL,
                                 max_tokens=4000)).get("groups", [])
            except Exception as e:
                print(name, "verify4 failed", type(e).__name__, file=sys.stderr)
                continue
            for x in raw:
                try:
                    g = part[int(x["n"]) - 1]
                    d = dict(alone=[float(v) for v in x["alone"]], all=float(x["all"]), other=float(x["other"]))
                    if len(d["alone"]) == len(g["members"]):
                        done[key(g)] = dict(d, strength=strength(d))
                except Exception:
                    pass
        json.dump(done, open(path, "w"), indent=1)
    return done


if __name__ == "__main__":
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(judged, G.names_of(sys.argv[1])))
    import numpy as np
    s = [d["strength"] for r in res for d in r.values()]
    print(len(res), "databases;", len(s), "groups; mean strength %.2f; share >= 0.5: %.2f" % (np.mean(s), np.mean(np.array(s) >= 0.5)))
