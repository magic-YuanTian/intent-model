"""Relation between the members of an exclusive group (offline, one LLM call per database).

groups.verified asks "how often is it open which member is meant", which rates first name / last
name highly (a user who says "name" wants both: nothing is open) and rates real alternatives
low when they are unusual. Here the judge first names the RELATION, then scores it:

  duplicates    the members store the same information twice (name / full_name, two copies of a table)
  alternatives  different information of the same kind; ONE member alone is a complete answer and a
                user's broader word does not say which (salary range / hourly rate; employer / agency)
  parts         pieces of one composite answer that are given together (first / last name,
                street / city / zip, start / end date, month / year)
  different     different kinds of thing; no single everyday word asks for either

    strength = P(duplicates) + P(alternatives)

    python verify3.py <group>          # test | fewshot | ambiqt-dev | ambiqt-heldout | ambiqt-tables
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import groups as G
from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE, _json, chat

PROMPT = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Below are candidate groups of schema elements (columns, or whole tables). For each group decide
how its members relate, looking at the names AND the sample values:

  "duplicates":   the members hold the same information stored twice (possibly formatted
                  differently, or two tables holding the same kind of rows under different names).
  "alternatives": the members hold DIFFERENT information of the same kind about the same thing,
                  such that some everyday word a user might say covers each of them, and a
                  correct answer could be any ONE member alone. Examples: salary_range / hourly_rate
                  ("pay"), hiring_company / recruitment_agency ("recruiter"), star_rating /
                  written_review ("rating"), list_price / sale_price ("price"), head_chef /
                  sous_chef tables ("chef").
  "parts":        the members are pieces that together make ONE answer, so a user who uses the
                  broader word expects them all at once. Examples: first_name / last_name ("name"),
                  street / city / zip ("address"), start_date / end_date ("period"), month / year
                  ("date"), latitude / longitude.
  "different":    different kinds of thing, a thing and its detail, a key and the column that
                  refers to it, or only a catch-all word ("details", "info") would cover them.

Give probabilities for the four relations that sum to 1. Be generous to "alternatives" when a
plausible everyday umbrella word exists, even if the pairing is unusual; reserve "parts" for
members that are normally reported together.

Groups:
{groups}

Return JSON only:
{{"groups": [{{"n": <group number>, "word": "<best umbrella word>", "duplicates": p, "alternatives": p, "parts": p, "different": p}}]}}"""

KEYS = ("duplicates", "alternatives", "parts", "different")


def judged(name: str) -> list[dict]:
    path = CACHE / f"groups_verify3_{name}.json"
    done = json.load(open(path)) if path.exists() else {}
    gs = G.space(name)
    key = lambda g: "|".join(sorted(g["members"]))
    todo = [g for g in gs if key(g) not in done]
    if todo:
        db = load_database(name)
        schema, fks = schema_text(db)
        for lo in range(0, len(todo), 25):
            part = todo[lo:lo + 25]
            lst = "\n".join(f"{i + 1}. {g['kind']}: {', '.join(g['members'])}" for i, g in enumerate(part))
            try:
                raw = _json(chat(PROMPT.format(db=name, schema=schema, fks=fks, groups=lst), model=G.MODEL,
                                 max_tokens=6000)).get("groups", [])
            except Exception as e:
                print(name, "verify3 failed", type(e).__name__, file=sys.stderr)
                continue
            for x in raw:
                try:
                    p = [max(float(x.get(k, 0)), 0.0) for k in KEYS]
                    s = sum(p) or 1.0
                    done[key(part[int(x["n"]) - 1])] = dict(zip(KEYS, [v / s for v in p]), word=str(x.get("word", "")))
                except Exception:
                    pass
        json.dump(done, open(path, "w"), indent=1)
    out = []
    for g in gs:
        d = done.get(key(g), dict(duplicates=0.0, alternatives=0.5, parts=0.25, different=0.25, word=""))
        out.append(dict(g, rel={k: d[k] for k in KEYS}, strength=d["duplicates"] + d["alternatives"], word=d["word"]))
    return out


if __name__ == "__main__":
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(judged, G.names_of(sys.argv[1])))
    import collections
    c = collections.Counter(max(KEYS, key=lambda k: g["rel"][k]) for r in res for g in r)
    print(len(res), "databases;", dict(c))
