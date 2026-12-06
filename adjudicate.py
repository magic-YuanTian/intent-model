"""Are the detector's "false alarms" on the generated test sets real errors?  The generated labels only say
whether a question is open for the site it was written for; with more sites listed, a question can be
open for another one.  An annotator judges each flagged not-open question against the site that fired.

    READER_TAG=N python adjudicate.py export <name>     # jobs (task adjud_<name>)
    python adjudicate.py score <name>
"""
import collections, json, sys
import offline_llm as OL
from vector_index import CACHE

PROMPT = """A detector flagged the questions below as ambiguous for this database, each because of one "site": a
place in the database where two exclusive readings are possible. For every numbered item decide whether
the question, as worded, REALLY leaves the two readings of that site open, so that a careful analyst would
have to ask back (true), or whether the wording, the schema or plain common sense settles one reading, or
the site has nothing to do with the question (false). Be strict: when one reading is clearly the natural
one, answer false.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}

Items:
{items}

Return JSON only: {{"1": {{"real": true or false, "why": "a few words"}}, ...}}"""


def export(name):
    import detector as D, eval_kinds as EK
    from base_intents import load_database
    from pipeline import schema_text
    by = collections.defaultdict(list)
    for tag in ("test", "test2"):
        g = json.load(open(CACHE / f"trigdata_{tag}.json"))
        F = EK.feats([(r["db"], r["q"]) for r in g])
        for r in g:
            f = F[(r["db"], r["q"])]
            if r["label"] == "open" or D.score(f, True) < .5:
                continue
            t = max(f["triggers"], key=lambda t: t["open"], default=None)
            grp = [d for d in D.U.decide(f)]
            if t is not None and t["open"] >= .5:
                site = f"{t['kind']} {t['slot']}: {t['name']} ; readings: " + " | ".join(t["readings"])
            else:
                site = "E: one word for several elements: " + " | ".join(grp[0]["members"])
            by[r["db"]].append(dict(set=tag, q=r["q"], label=r["label"], site=site))
    json.dump(by, open(CACHE / f"adjud_{name}.json", "w"), indent=1)
    print(OL.export(f"adjud_{name}", {db: PROMPT.format(db=db, schema=schema_text(load_database(db))[0],
          items="\n".join(f"{i + 1}. {x['q']}\n   site: {x['site']}" for i, x in enumerate(xs))) for db, xs in by.items()}),
          "jobs;", sum(len(v) for v in by.values()), "flagged not-open questions")


def score(name):
    by = json.load(open(CACHE / f"adjud_{name}.json")); A = OL.collect(f"adjud_{name}")
    c = collections.Counter()
    for db, xs in by.items():
        for i, x in enumerate(xs):
            v = (A.get(db) or {}).get(str(i + 1))
            if v is not None:
                x["real"] = bool(v.get("real")); c[(x["site"].split(":")[0] + ":" + " ".join(x["site"].split(": ")[1].split(" ")[:2]), x["real"])] += 1
    json.dump(by, open(CACHE / f"adjud_{name}.json", "w"), indent=1)
    tot = sum(c.values()); real = sum(v for (k, r), v in c.items() if r)
    print(f"{tot} flagged not-open questions judged: {real} really ambiguous for the site that fired, {tot - real} true false alarms")
    for k in sorted({k for k, _ in c}):
        print(f"   {k:34s} really ambiguous {c[(k, True)]:3d}   false alarm {c[(k, False)]:3d}")


if __name__ == "__main__":
    {"export": export, "score": score}[sys.argv[1]](sys.argv[2])
