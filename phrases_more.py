"""Offline: more everyday expressions for each exclusive group (the words a user may say when any member
could be meant). Cache: .cache/phrases_more_{db}.json {group key: [expressions]}
    python phrases_more.py export fewshot ambiqt-dev     # write jobs; a subagent answers them (offline-llm skill)
    python phrases_more.py ingest fewshot ambiqt-dev"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
import groups as G
import either_both as EB
from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE, _json, chat
PROMPT = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}

Each group below lists schema elements that one broader everyday expression can stand for, with the
expressions found so far. For each group add up to 8 MORE expressions a real user might use when ANY of
the members could be meant - so that hearing the expression alone you could not tell which member they
want. Include different word classes where natural: nouns ("extras", "rating"), verbs ("rated",
"located", "offers", "paid"), adjectives ("experienced", "biggest"). Single words or very short phrases.
Do not give an expression that clearly points to one member only, and do not repeat member names.

Groups:
{groups}

Return JSON only: {{"groups": [{{"n": <group number>, "more": ["...", "..."]}}]}}"""
key = lambda g: "|".join(sorted(g["members"]))
def more(name: str) -> dict:
    path = CACHE / f"phrases_more_{name}.json"
    done = json.load(open(path)) if path.exists() else {}
    todo = [g for g in G.space(name) if key(g) not in done]
    if todo:
        schema, _ = schema_text(load_database(name))
        for lo in range(0, len(todo), 20):
            part = todo[lo:lo + 20]
            lst = "\n".join(f"{i + 1}. {g['kind']}: {', '.join(g['members'])}   so far: {', '.join(g['phrases'])}" for i, g in enumerate(part))
            try:
                raw = _json(chat(PROMPT.format(db=name, schema=schema, groups=lst), model=G.MODEL, max_tokens=6000)).get("groups", [])
            except Exception as e:
                print(name, "failed", type(e).__name__, file=sys.stderr); continue
            for x in raw:
                try: done[key(part[int(x["n"]) - 1])] = [str(p).strip() for p in x.get("more", []) if str(p).strip()][:8]
                except Exception: pass
        json.dump(done, open(path, "w"), indent=1)
    return done
TASK = "phrases_more"


def extended(name: str) -> dict:
    """{group key: extra expressions} for the strong groups of a database (empty if not generated)."""
    path = CACHE / f"phrases_more_{name}.json"
    if not path.exists():
        return {}
    more, keep = json.load(open(path)), {key(g) for g in strong(name)}
    return {k: v for k, v in more.items() if k in keep and v}


def strong(name: str) -> list[dict]:
    """The groups whose word list is worth extending: those that can make a question ambiguous
    (normalised strength >= 0.5; on databases without the first judge, v3 strength >= 0.5), except
    look-alike groups, whose members are the same thing under two names and need no broader word."""
    import verify3 as V3
    v1p = CACHE / f"groups_verify_{name}.json"
    v1 = json.load(open(v1p)) if v1p.exists() else None
    gs = V3.judged(name)
    if v1 is None:
        return [g for g in gs if g["strength"] >= 0.5 and g.get("source") != "lookalike"]
    st = [(v1.get(key(g), {}).get("strength", 0.5) + g["strength"]) / 2 for g in gs]
    top = max(sum(sorted(st, reverse=True)[:3]) / max(min(len(st), 3), 1), 0.05)
    return [g for g, s in zip(gs, st) if s / top >= 0.5 and g.get("source") != "lookalike"]


def export(names: list[str]) -> None:
    """One job per database (strong groups only), answered by a subagent (offline_llm.py); no API call."""
    import offline_llm as OL
    jobs = {}
    for name in names:
        path = CACHE / f"phrases_more_{name}.json"
        done = json.load(open(path)) if path.exists() else {}
        todo = [g for g in strong(name) if key(g) not in done]
        if todo:
            schema, _ = schema_text(load_database(name))
            lst = "\n".join(f"{i + 1}. {g['kind']}: {', '.join(g['members'])}   so far: {', '.join(g['phrases'])}" for i, g in enumerate(todo))
            jobs[name] = PROMPT.format(db=name, schema=schema, groups=lst)
    print(OL.export(TASK, jobs), "new jobs;", len(OL.pending(TASK)), "pending;",
          sum(j.count("so far:") - 1 for j in jobs.values()), "groups")


def ingest(names: list[str]) -> None:
    """Answers -> .cache/phrases_more_<db>.json. Group numbers follow the same order as in export."""
    import offline_llm as OL
    ans, n = OL.collect(TASK), 0
    for name in names:
        if name not in ans:
            continue
        path = CACHE / f"phrases_more_{name}.json"
        done = json.load(open(path)) if path.exists() else {}
        todo = [g for g in strong(name) if key(g) not in done]
        for x in ans[name].get("groups", []):
            try:
                done[key(todo[int(x["n"]) - 1])] = [str(p).strip() for p in x.get("more", []) if str(p).strip()][:8]
                n += 1
            except Exception:
                pass
        json.dump(done, open(path, "w"), indent=1)
    print(n, "groups ingested")


if __name__ == "__main__":
    split = json.load(open("ambrosia_split.json"))
    names = [n for w in sys.argv[2:] for n in (split[w] if w in split else EB.group(w))]
    {"export": export, "ingest": ingest}[sys.argv[1]](names)
