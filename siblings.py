"""Structural candidates for exclusive groups: sibling references.

A table T that points to two different tables A and B (two foreign keys) describes each of its rows
by two parallel entities: a film has a studio and a director, an internship has an industry sector and
a project. One everyday word in a question about T ("creator", "topic", "location") can stand for
either. The LLM proposal pass rarely lists these because the two entities live in different tables.
Here they are enumerated from the foreign keys (no LLM); an offline judge then gives each candidate its
relation probabilities, strength and everyday words, exactly as for the other groups.

    python siblings.py count  <which>      # candidates per database group (no LLM)
    python siblings.py export <which>      # jobs for a subagent (offline-llm skill)
    python siblings.py ingest <which>      # answers -> .cache/groups_siblings_<db>.json + judge caches
"""
from __future__ import annotations

import itertools
import json
import sys

from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE

TASK = "siblings"

PROMPT = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Each candidate below is a pair of tables that the same table points to, so each row of that table is
described by one row of each. For each candidate decide whether ONE everyday word in a question about
the pointing table could stand for either of the two, leaving it open which one the user wants
(a film's "creator": its studio or its director; an internship's "topic": its industry sector or its
project; a library's "location": its building or its university).

Give, for each candidate:
  the probabilities of four relations, summing to 1:
    "duplicates":   the two hold the same information stored twice
    "alternatives": different information of the same kind about the same thing; some everyday word
                    covers both and a correct answer could be any ONE of them alone
    "parts":        pieces that together make one answer, a user expects both at once
    "different":    different kinds of thing (a customer and a product, a person and a date), a thing
                    and its detail, or only a catch-all word ("details", "info") would cover them
  "strength" from 0 to 1: how often a question that uses the broader word would leave it truly open
                    which of the two is meant (1.0 nearly always, 0.5 sometimes, 0.0 never)
  "words": up to 5 everyday words or short phrases a user would say that could mean either one
           (nouns, and verbs such as "made by", "located", "issued by" where natural); an empty list
           when there is none

Most pairs of tables are simply different things: be strict, and give high "alternatives" only when you
can name a real everyday word that a user would use without saying which one they mean.

Candidates:
{items}

Return JSON only: {{"candidates": [{{"n": 1, "duplicates": p, "alternatives": p, "parts": p, "different": p, "strength": s, "words": ["..."]}}]}}"""


def candidates(db) -> list[dict]:
    """Pairs of different tables referenced by the same table; `via` is the pointing table."""
    ref = {}
    for fk in db.foreign_keys:
        a, b = sorted(fk)
        ta, tb = a.split(".")[0], b.split(".")[0]
        if ta != tb:
            ref.setdefault(ta, set()).add(tb)
            ref.setdefault(tb, set()).add(ta)
    # a table "points to" its neighbours; lookup tables have one neighbour, so pairs come from hubs
    out = {}
    for t, ns in ref.items():
        for a, b in itertools.combinations(sorted(ns), 2):
            if (a, b) not in out and b not in ref.get(a, ()):          # a and b not directly linked
                out[(a, b)] = t
    return [dict(kind="tables", members=[a, b], via=t) for (a, b), t in sorted(out.items())]


def _path(name):
    return CACHE / f"groups_siblings_{name}.json"


def load(name: str) -> list[dict]:
    """Judged sibling groups of a database (empty if the pass was not run for it)."""
    p = _path(name)
    return json.load(open(p)) if p.exists() else []


def export(names: list[str]) -> None:
    import offline_llm as OL
    jobs = {}
    for name in names:
        if _path(name).exists():
            continue
        db = load_database(name)
        cs = candidates(db)
        if not cs:
            json.dump([], open(_path(name), "w"))
            continue
        schema, fks = schema_text(db)
        items = "\n".join(f"{i + 1}. {c['members'][0]} / {c['members'][1]}   (both pointed to by {c['via']})" for i, c in enumerate(cs))
        jobs[name] = PROMPT.format(db=name, schema=schema, fks=fks, items=items)
    print(OL.export(TASK, jobs), "new jobs;", len(OL.pending(TASK)), "pending")


def ingest(names: list[str]) -> None:
    """Writes the sibling groups and their two strength entries (groups_verify, groups_verify3)."""
    import offline_llm as OL
    ans, n = OL.collect(TASK), 0
    key = lambda ms: "|".join(sorted(ms))
    for name in names:
        if name not in ans or _path(name).exists():
            continue
        cs, out = candidates(load_database(name)), []
        v1p, v3p = CACHE / f"groups_verify_{name}.json", CACHE / f"groups_verify3_{name}.json"
        v1 = json.load(open(v1p)) if v1p.exists() else {}
        v3 = json.load(open(v3p)) if v3p.exists() else {}
        for x in ans[name].get("candidates", []):
            try:
                c = cs[int(x["n"]) - 1]
                p = [max(float(x.get(k, 0)), 0.0) for k in ("duplicates", "alternatives", "parts", "different")]
                s = sum(p) or 1.0
                words = [str(w).strip() for w in x.get("words", []) if str(w).strip()][:5]
                k = key(c["members"])
                if not words or k in v3:                    # no everyday word, or already a group
                    continue
                v3[k] = dict(zip(("duplicates", "alternatives", "parts", "different"), [v / s for v in p]), word=words[0])
                v1[k] = {"strength": float(x.get("strength", 0)), "word": words[0]}
                out.append(dict(kind="tables", members=c["members"], entity=c["via"], phrases=words, source="siblings"))
                n += 1
            except Exception:
                pass
        json.dump(v1, open(v1p, "w"), indent=1)
        json.dump(v3, open(v3p, "w"), indent=1)
        json.dump(out, open(_path(name), "w"), indent=1)
    print(n, "sibling groups ingested")


if __name__ == "__main__":
    split = json.load(open("ambrosia_split.json"))
    import either_both as EB
    names = [n for w in sys.argv[2:] for n in (split[w] if w in split else EB.group(w))]
    if sys.argv[1] == "count":
        c = [len(candidates(load_database(n))) for n in names]
        print(len(names), "databases;", sum(c), "candidates;", sum(1 for x in c if x), "databases with any; max", max(c))
    else:
        {"export": export, "ingest": ingest}[sys.argv[1]](names)
