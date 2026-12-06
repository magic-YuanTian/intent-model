"""Offline construction for any database, with the LLM steps answered by subagents (no API).

Every LLM call of the construction code (group proposal, look-alike passes, strength judges) goes
through `chat()` below: if the answer file exists it is returned, otherwise the prompt is written as a
job (offline_llm, task "build") and the step stops.  Run, let a subagent answer the pending jobs
(offline-llm skill), run again; three or four rounds finish a database:

    round 1  propose groups, look-alike columns per table, look-alike across tables, sibling references
    round 2  completion pass of the proposal (needs round 1)
    round 3  the two strength judges (need the full group space)

    python build_db.py <db> [<db> ...]        # advance every database as far as the answers allow
"""
import hashlib, json, sys
import offline_llm as OL

TASK = "build"


class Pending(BaseException):
    """An LLM answer is missing.  BaseException so that the steps' `except Exception` does not hide it."""


def chat(prompt: str, **_) -> str:
    jid = hashlib.sha1(prompt.encode()).hexdigest()[:16]
    out = OL.ROOT / TASK / f"{jid}.out.json"
    if out.exists():
        return json.dumps(json.load(open(out)))
    OL.export(TASK, {jid: prompt})
    raise Pending(jid)


def advance(name: str) -> str:
    """Runs the construction steps of one database in order; returns "done" or what it waits for."""
    import confusable, groups as G, siblings, verify3 as V3
    from base_intents import load_database
    for m in (confusable, G, V3):
        m.chat = chat
    db = load_database(name)
    waiting = []
    for label, step in (("proposal", lambda: G.groups(name)), ("look-alike per table", lambda: confusable.schema_groups(db)),
                        ("look-alike across tables", lambda: confusable.cross_groups(db))):
        try:
            step()
        except Pending:
            waiting.append(label)
    if not siblings._path(name).exists():
        siblings.ingest([name])
        if not siblings._path(name).exists():
            siblings.export([name])
            if not siblings._path(name).exists():
                waiting.append("sibling references")
    if waiting:
        return "waiting: " + ", ".join(waiting)
    for label, step in (("strength judge 1", lambda: G.verified(name)), ("strength judge 2", lambda: V3.judged(name))):
        try:
            step()
        except Pending:
            waiting.append(label)
    return "waiting: " + ", ".join(waiting) if waiting else f"done ({len(G.space(name))} groups)"


if __name__ == "__main__":
    OL.unbundle(TASK); OL.unbundle("siblings")
    for n in sys.argv[1:]:
        print(f"{n:40s} {advance(n)}")
    print(len(OL.pending(TASK)), "build jobs and", len(OL.pending("siblings")), "sibling jobs pending")
