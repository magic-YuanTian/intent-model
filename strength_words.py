"""Word-first strength of exclusive groups (offline; answered by a subagent, see the offline-llm skill).

The earlier judges look at the members and ask whether they are alternatives. Many real groups fail
that test in isolation (pay range / benefits) although one everyday word joins them ("the offer").
Here the judge starts from the words: which everyday words would a user say such that it stays open
which member is meant? A group with such a word is strong, and the words extend its word list.

    python strength_words.py export <db set or 'pilot'>     # jobs
    python strength_words.py ingest <db set or 'pilot'>     # -> .cache/groups_verify5_<db>.json
"""
from __future__ import annotations

import json
import random
import sys

import groups as G
from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE

TASK = "strength_words"
PROMPT = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Each group below lists schema elements (columns, or whole tables). For each group, think of the
questions a real user would ask about this database and answer:

  "words": the everyday words or short phrases (at most 6) a user might say such that, hearing the
           question, you could NOT tell which member of the group they want, and any single member
           would be a reasonable answer. Think of nouns ("the offer" for pay range / benefits, "rating"
           for stars / written review, "location" for street / neighbourhood), verbs and question
           words ("where is it", "who made it", "how is it rated", "how many people") and adjectives
           ("experienced", "biggest"). Do not list catch-all words that fit any column ("details",
           "information", "data"), and do not list a word that names one member.
           Give an empty list when no such word exists.
  "open":  0 to 1. Take your best word. Of the users who say it, what share leave it truly open which
           member they want? Low when most of them would expect ALL members together as one answer
           (first name / last name for "name"; latitude / longitude), or when the word really points
           to one member. 0 when "words" is empty.

Groups:
{groups}

Return JSON only: {{"groups": [{{"n": 1, "words": ["..."], "open": 0.0}}]}}"""
key = lambda g: "|".join(sorted(g["members"]))


def names_of(which: str) -> list[str]:
    split = json.load(open("ambrosia_split.json"))
    if which == "pilot":                                # 24 build-half databases, fixed
        return sorted(random.Random(1).sample(split["build"], 24))
    if which in split:
        return split[which]
    import either_both as EB
    return EB.group(which)


def load(name: str) -> dict:
    p = CACHE / f"groups_verify5_{name}.json"
    return json.load(open(p)) if p.exists() else {}


def export(names):
    import offline_llm as OL
    jobs = {}
    for name in names:
        done = load(name)
        todo = [g for g in G.space(name) if key(g) not in done]
        if todo:
            schema, fks = schema_text(load_database(name))
            lst = "\n".join(f"{i + 1}. {g['kind']}: {', '.join(g['members'])}" for i, g in enumerate(todo))
            jobs[name] = PROMPT.format(db=name, schema=schema, fks=fks, groups=lst)
    print(OL.export(TASK, jobs), "new jobs;", len(OL.pending(TASK)), "pending")


def ingest(names):
    import offline_llm as OL
    ans, n = OL.collect(TASK), 0
    for name in names:
        if name not in ans:
            continue
        done = load(name)
        todo = [g for g in G.space(name) if key(g) not in done]
        for x in ans[name].get("groups", []):
            try:
                words = [str(w).strip() for w in x.get("words", []) if str(w).strip()][:6]
                done[key(todo[int(x["n"]) - 1])] = {"open": float(x.get("open", 0)) if words else 0.0, "words": words}
                n += 1
            except Exception:
                pass
        json.dump(done, open(CACHE / f"groups_verify5_{name}.json", "w"), indent=1)
    print(n, "groups ingested")


if __name__ == "__main__":
    {"export": export, "ingest": ingest}[sys.argv[1]]([n for w in sys.argv[2:] for n in names_of(w)])
