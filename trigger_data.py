"""Questions tied to known triggers, for training and testing the reading model on every ambiguity kind.

For a database we sample triggers (triggers.py + the element groups of groups.space) and ask an offline
annotator, for each trigger, for one question that leaves its readings open and two that each select one
reading, plus plain questions.  Each row is (question, trigger text, none / named / open).

    python trigger_data.py export <tag> <db> ...     # jobs (task trigdata_<tag>) for a subagent
    python trigger_data.py build <tag>               # -> .cache/trigdata_<tag>.json
"""
import json, os, random, sys
import offline_llm as OL
import triggers as TR
from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE

PER_KIND = {"E": 3, "O": 4, "X": 2}
PROMPT = """You are writing test questions for a text-to-SQL system. Users ask in plain English and never see the
schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}

Below are places in this database where a question can have two or more exclusive readings that give
different answers. For each numbered place write, as a real user would ask (normal, complete requests
with ordinary context; do not copy column names with underscores):
  "open":     one question that touches this place and whose wording does NOT select a reading, so a
              careful analyst would have to ask back or guess;
  "resolved": two questions, as close to the open one as possible, each reworded so that exactly one
              reading fits. Give the index of that reading (0-based).
If no natural question can leave this place open, return "open": null and "resolved": [] for it.
Then write 4 "plain" questions that are clear and touch none of the listed places.

Places:
{places}

Return JSON only:
{{"places": [{{"n": 1, "open": "..." or null, "resolved": [{{"q": "...", "reading": 0}}, {{"q": "...", "reading": 1}}]}}],
  "plain": ["...", "...", "...", "..."]}}"""


def text(t: dict) -> str:
    """The trigger as the reading model sees it."""
    return f"{t['kind']} {t['slot']}: {t['name']} ; readings: " + " | ".join(t["readings"])


def sample(name: str, seed: int = 0) -> list[dict]:
    import groups as G
    db = load_database(name)
    ts = TR.triggers(db)
    try:
        for g in G.space(name):
            ts.append(dict(kind="E", slot="any", name=" / ".join(g["phrases"][:3]) or "same thing", elements=g["members"],
                           readings=list(g["members"]), source=g.get("source", "")))
    except Exception:
        pass
    rng = random.Random(f"{seed}:{name}")
    only = os.environ.get("TRIG_ONLY")                   # targeted top-up, e.g. "group,join": only these slots
    if only:
        pool = [t for t in ts if t["slot"] in only.split(",") and t["name"].startswith(os.environ.get("TRIG_NAME", ""))]
        rng.shuffle(pool)
        return pool[:4]
    out = []
    for kind in "EOX":
        pool = [t for t in ts if t["kind"] == kind]
        by = {}
        for t in pool:                                   # spread over the different trigger types of a kind
            by.setdefault((t["slot"], t["name"].split(" ")[0] if kind != "E" else t.get("source", t["slot"])), []).append(t)
        keys = sorted(by, key=str); rng.shuffle(keys)
        picked = [rng.choice(by[k]) for k in keys[:PER_KIND[kind]]]
        rest = [t for t in pool if t not in picked]; rng.shuffle(rest)
        out += (picked + rest)[:PER_KIND[kind]]
    return out


def places(tag: str) -> dict:
    """The triggers sampled for each database of a tag, frozen at export time (triggers.py may change)."""
    p = CACHE / f"trigdata_{tag}_places.json"
    return json.load(open(p)) if p.exists() else {}


MANY = """
For this batch write {n} DIFFERENT open questions per place (they ask for different things in different
wording), so "open" is a list of {n} strings, and "resolved" has two rewrites of each open question
(one per reading, {m} in total)."""


def export(tag: str, names: list[str], chosen: dict | None = None, n_open: int = 1, note: str = "") -> None:
    """chosen: {database: [triggers]} for a targeted top-up of some trigger types (default: sample())."""
    jobs, n, fr = {}, 0, places(tag)
    for name in names:
        if name in fr:
            continue
        ts = chosen[name] if chosen else sample(name)
        if not ts:
            continue
        fr[name] = ts
        listing = "\n".join(f"{i + 1}. [{t['kind']}, {t['slot']}] {t['name']}\n   readings: " +
                           " ; ".join(f"({j}) {r}" for j, r in enumerate(t["readings"])) for i, t in enumerate(ts))
        jobs[name] = PROMPT.format(db=name, schema=schema_text(load_database(name))[0],
                                   places=listing + (MANY.format(n=n_open, m=2 * n_open) if n_open > 1 else "") + note); n += len(ts)
    json.dump(fr, open(CACHE / f"trigdata_{tag}_places.json", "w"), indent=1)
    print(OL.export(f"trigdata_{tag}", jobs), "new jobs;", n, "triggers")


def build(tag: str) -> list[dict]:
    rows, fr = [], places(tag)
    for name, a in OL.collect(f"trigdata_{tag}").items():
        ts = fr[name]
        for p in a.get("places", []):
            try:
                t = ts[int(p["n"]) - 1]
            except Exception:
                continue
            base = dict(db=name, kind=t["kind"], slot=t["slot"], trigger=text(t), elements=t["elements"])
            for q in (p.get("open") if isinstance(p.get("open"), list) else [p.get("open")]):
                if q:
                    rows.append(dict(base, q=str(q), label="open"))
            for r in p.get("resolved") or []:
                if r.get("q"):
                    rows.append(dict(base, q=str(r["q"]), label="named", reading=r.get("reading")))
        for q in a.get("plain", []):
            rows.append(dict(db=name, kind="", slot="", trigger="", elements=[], q=str(q), label="plain"))
    json.dump(rows, open(CACHE / f"trigdata_{tag}.json", "w"), indent=1)
    import collections
    print(len(rows), "rows", dict(collections.Counter((r["kind"], r["label"]) for r in rows)))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3:])
    else:
        build(sys.argv[2])
