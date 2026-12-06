"""Offline: is a group "parts of one whole"?  (latitude + longitude = coordinates, min + max = range)

A group is exclusive only if its members are rival candidates for what a word means.  When the members
are complementary parts that a question about the whole normally wants together, the word is not
ambiguous.  This judge gives each strong group P(whole).  Cache: .cache/groups_whole_{db}.json {key: p}
    python whole.py export build          # jobs for a subagent (offline-llm skill)
    python whole.py ingest build
"""
import json, sys
import either_both as EB
import phrases_more as PM
from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE

TASK = "whole"
key = PM.key
PROMPT = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Relevant schema (table: column (type) [sample values]):
{schema}

Each group below lists schema elements and the everyday words a user may say for them. Suppose a user
uses one of those words in a question and names no member. Decide which case the group is:

WHOLE - the members are complementary parts of one thing, so a normal answer simply returns all of
  them together and nobody would ask "which one do you mean?".
  Examples: latitude, longitude ("coordinates"); min_salary, max_salary ("salary range");
  first_name, last_name ("name"); street, city, zip ("address"); width, height, depth ("dimensions").
RIVALS - the members are different candidates for what the word refers to; the user may well want just
  one of them, and a careful assistant would ask or would have to guess.
  Examples: billing_address, shipping_address ("address"); list_price, sale_price ("price");
  teachers table, teaching_assistants table ("instructors"); created_at, published_at ("date").

Give p_whole between 0 and 1: your probability that the group is WHOLE.

Groups:
{groups}

Return JSON only: {{"groups": [{{"n": <group number>, "p_whole": <0..1>}}]}}"""


def load(name: str) -> dict:
    p = CACHE / f"groups_whole_{name}.json"
    return json.load(open(p)) if p.exists() else {}


def todo(name: str) -> list[dict]:
    done = load(name)
    return [g for g in PM.strong(name) if key(g) not in done]


def export(names: list[str]) -> None:
    import offline_llm as OL
    jobs, n = {}, 0
    for name in names:
        gs = todo(name)
        if not gs:
            continue
        tabs = {m.split(".")[0] for g in gs for m in g["members"]}
        schema, _ = schema_text(load_database(name))
        schema = "\n".join(l for l in schema.split("\n") if l.split(":")[0] in tabs)
        lst = "\n".join(f"{i + 1}. {g['kind']}: {', '.join(g['members'])}   words: {', '.join(g['phrases'])}" for i, g in enumerate(gs))
        jobs[name] = PROMPT.format(db=name, schema=schema, groups=lst); n += len(gs)
    print(OL.export(TASK, jobs), "new jobs;", len(OL.pending(TASK)), "pending;", n, "groups")


def ingest(names: list[str]) -> None:
    import offline_llm as OL
    ans, n = OL.collect(TASK), 0
    for name in names:
        if name not in ans:
            continue
        done, gs = load(name), todo(name)
        for x in ans[name].get("groups", []):
            try:
                done[key(gs[int(x["n"]) - 1])] = min(1.0, max(0.0, float(x["p_whole"]))); n += 1
            except Exception:
                pass
        json.dump(done, open(CACHE / f"groups_whole_{name}.json", "w"), indent=1)
    print(n, "groups ingested")


if __name__ == "__main__":
    split = json.load(open("ambrosia_split.json"))
    names = [n for w in sys.argv[2:] for n in (split[w] if w in split else EB.group(w))]
    {"export": export, "ingest": ingest}[sys.argv[1]](names)
