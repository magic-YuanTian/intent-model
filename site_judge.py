"""Pooled, blind judging of ambiguity sites: precision and pooled recall of each way of listing sites.

For each pilot database the sites of all sources (our pipeline; an LLM asked directly, several runs) are pooled,
shuffled and shown without their source to a judge, who says for each site whether it is a real ambiguity site and
which earlier site (if any) describes the same ambiguity.  From the answers:
  precision of a source = share of its sites judged real
  pooled recall         = share of the distinct real sites (over all sources) that the source contains
    python site_judge.py export <tag>      # one job per database (task site_judge_<tag>)
    python site_judge.py score <tag>
"""
import collections, json, random, sqlite3, sys
import offline_llm as OL, site_propose as P, site_verify as SV
from base_intents import load_database
from vector_index import CACHE

PROMPT = """You are auditing a list of candidate AMBIGUITY SITES for a text-to-SQL system on one database.
Users ask in plain English and never see the schema.

A candidate is a REAL ambiguity site only if all three hold:
 (a) there is natural wording a user could plausibly use that leaves the choice open,
 (b) each listed reading is something a reasonable user could intend with that wording,
 (c) the readings would give different results on this database.

Database schema:
{schema}

Candidates:
{items}

For every candidate answer:
  "real": true or false
  "why":  one of "ok", "no natural wording", "implausible reading", "same result", "malformed"
  "dup":  the number of an EARLIER candidate that describes the same ambiguity (same things competing), or null

JSON only: {{"1": {{"real": true, "why": "ok", "dup": null}}, "2": ...}}"""


def pooled(tag):
    """{db: [site dict with src, outcome, text]} in a fixed shuffled order."""
    runs = sorted(p.name for p in OL.ROOT.glob(f"site_propose_{tag}_r*"))
    ids = {f"d{i:02d}": db for i, db in enumerate(P.pilot_dbs())}
    ans = {r: {ids.get(k, k): v for k, v in OL.collect(r).items()} for r in runs}
    out = {}
    for name in P.pilot_dbs():
        db = load_database(name)
        con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True); con.text_factory = lambda b: b.decode("utf-8", "replace")
        ss = []
        import triggers as TR, verify3 as V3
        for g in V3.judged(name) if (CACHE / f"groups_verify3_{name}.json").exists() else []:
            s = dict(source="group", kind=g["kind"], name=g.get("word") or "", members=g["members"])
            ss.append(dict(s, src="ours", text=f'wording: {", ".join([g.get("word") or ""] + g.get("phrases", [])[:3])} | competing: {" / ".join(g["members"])}'))
        for t in TR.triggers(db):
            s = dict(source="rule", kind=t["kind"], slot=t["slot"], name=t["name"], members=t["elements"])
            ss.append(dict(s, src="ours", text=f'wording: {t["name"]} | competing: {" / ".join(t["readings"])}'))
        for r in runs:
            for s, raw in zip(P.to_sites(db, ans[r].get(name, {})), ans[r].get(name, {}).get("sites", [])):
                if s["members"]:
                    ss.append(dict(s, src=r[-2:], text=f'wording: {raw.get("cue")} | items: {", ".join(s["members"])} | competing: {" / ".join(map(str, raw.get("readings", [])))}'))
        for s in ss:
            s["outcome"] = SV.check(con, db, s)[0]
        random.Random(0).shuffle(ss)
        out[name] = ss
    return out


def export(tag):
    from pipeline import schema_text
    S = pooled(tag)
    json.dump(S, open(CACHE / f"site_judge_{tag}_sites.json", "w"))
    jobs = {f"d{i:02d}": PROMPT.format(schema=schema_text(load_database(db))[0], items="\n".join(f"{j + 1}. {s['text']}" for j, s in enumerate(ss)))
            for i, (db, ss) in enumerate(S.items())}
    print(OL.export(f"site_judge_{tag}", jobs), "jobs,", sum(len(v) for v in S.values()), "sites;", "\n".join(OL.bundle(f"site_judge_{tag}", 4)))


def score(tag):
    S = json.load(open(CACHE / f"site_judge_{tag}_sites.json"))
    A = OL.collect(f"site_judge_{tag}")
    tot = collections.Counter(); why = collections.defaultdict(collections.Counter); ex = collections.Counter()
    for i, (db, ss) in enumerate(S.items()):
        a = A.get(f"d{i:02d}")
        if not a:
            continue
        root = {}
        for j, s in enumerate(ss):
            v = a.get(str(j + 1), {})
            s["real"] = bool(v.get("real")); d = v.get("dup")
            root[j] = root.get(int(d) - 1, int(d) - 1) if isinstance(d, (int, str)) and str(d).isdigit() and 0 < int(d) <= j else j
            why[s["src"] if s["src"] == "ours" else "llm"][v.get("why")] += 1
            ex[("ours" if s["src"] == "ours" else "llm"), "pass" if s["outcome"] not in ("same", "empty") else "fail", s["real"]] += 1
        srcs = sorted({s["src"] for s in ss}) + ["llm merged", "ours verified", "ours + llm merged"]
        member = lambda s, k: (s["src"] == k or k == "llm merged" and s["src"] != "ours" or k == "ours verified" and s["src"] == "ours" and s["outcome"] not in ("same", "empty")
                               or k == "ours + llm merged")
        real = {root[j] for j, s in enumerate(ss) if s["real"]}
        for k in srcs:
            mine = [j for j, s in enumerate(ss) if member(s, k)]
            tot[k, "db"] += 1; tot[k, "n"] += len(mine); tot[k, "real"] += sum(ss[j]["real"] for j in mine)
            tot[k, "pool"] += len(real); tot[k, "hit"] += len({root[j] for j in mine if ss[j]["real"]})
            tot[k, "distinct"] += len({root[j] for j in mine})
    for k in sorted({k for k, _ in tot}):
        d = tot[k, "db"]
        print(f"{k:18s} dbs {d:2d} | sites/db {tot[k, 'n'] / d:5.1f} | judged real {100 * tot[k, 'real'] / max(tot[k, 'n'], 1):3.0f}% | "
              f"real distinct sites/db {tot[k, 'hit'] / d:5.1f} | pooled recall {100 * tot[k, 'hit'] / max(tot[k, 'pool'], 1):3.0f}% (pool {tot[k, 'pool'] / d:.1f}/db)")
    print("reasons:", {k: dict(v) for k, v in why.items()})
    print("execution check vs judge (source, check, judged real):", sorted(ex.items()))


if __name__ == "__main__":
    export(sys.argv[2]) if sys.argv[1] == "export" else score(sys.argv[2])
