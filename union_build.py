"""Union build: the word groups of several independent builds of one database (rebuild.py), end to end on BIRD.

A decision found only by a new build is added to the stored groups; its strength comes from the same two judges
(groups.VERIFY and verify3.PROMPT, task "union_judge"), it passes the same probe test, and the same checkpoint scores it.

    python union_build.py export          # the two judge jobs per database for the added groups
    python union_build.py feats           # GPU: scores BIRD dev + written questions on the added groups -> bird_feats_union.pkl
    python union_build.py report          # stored build against union build: flags, recall, false alarms, coverage
"""
import collections, json, pickle, sqlite3, sys
import numpy as np
import offline_llm as OL
from vector_index import CACHE

TASK = "union_judge"
OUT = CACHE / "bird_feats_union.pkl"
ADDED = CACHE / "union_added_bird.json"


def added():
    """db -> [group]: decisions of the new builds that the stored build does not have (no stored group shares two members)."""
    import rebuild as RB
    out = {}
    for db, d in RB.builds().items():
        runs = [n for n in sorted(d) if n != "stored"]; new = []
        for n in runs:
            for g in d[n]:
                if RB.match(g, d["stored"])[1] or RB.match(g, new)[1]:
                    continue
                g = dict(g, builds=1)
                for m in runs:                                    # also in the other new build: keep the common members
                    if m != n:
                        for h in d[m]:
                            common = [x for x in g["members"] if x in h["members"]]
                            if len(common) >= 2:
                                g = dict(g, members=common, builds=2); break
                new.append(g)
        out[db] = new
    return out


def export():
    import groups as G, verify3 as V3
    from base_intents import load_database
    from pipeline import schema_text
    A = added(); json.dump(A, open(ADDED, "w"), indent=1); jobs = {}
    for db, gs in A.items():
        if not gs:
            continue
        schema, fks = schema_text(load_database(db)); lst = "\n".join(f"{i + 1}. {g['kind']}: {', '.join(g['members'])}" for i, g in enumerate(gs))
        jobs[f"{db}__v1"] = G.VERIFY.format(db=db, schema=schema, fks=fks, groups=lst)
        jobs[f"{db}__v3"] = V3.PROMPT.format(db=db, schema=schema, fks=fks, groups=lst)
    print(OL.export(TASK, jobs), "jobs,", sum(map(len, A.values())), "added groups;", collections.Counter(g["builds"] for gs in A.values() for g in gs),
          "|", sum(map(len, jobs.values())) // 4, "prompt tokens (approx.)")


def judged_added():
    """db -> [group with raw strength and probe outcome]"""
    import group_probes as GP, verify3 as V3
    from base_intents import load_database
    A = json.load(open(ADDED)); J = OL.collect(TASK); out = {}
    for db, gs in A.items():
        d = load_database(db); con = sqlite3.connect(f"file:{d.path}?mode=ro", uri=True); con.text_factory = lambda b: b.decode("utf-8", "replace")
        v1 = {int(x["n"]): float(x.get("strength", 0)) for x in (J.get(f"{db}__v1") or {}).get("groups", []) if str(x.get("n", "")).isdigit() or isinstance(x.get("n"), int)}
        v3 = {}
        for x in (J.get(f"{db}__v3") or {}).get("groups", []):
            try:
                p = [max(float(x.get(k, 0)), 0.0) for k in V3.KEYS]; v3[int(x["n"])] = (p[0] + p[1]) / (sum(p) or 1.0)
            except Exception:
                pass
        res = []
        for i, g in enumerate(gs):
            oc = GP.verify(con, d, dict(source="llm word group", kind=g["kind"], slot="any", name="", members=g["members"], readings=g["members"]))[0]
            res.append(dict(g, raw=(v1.get(i + 1, 0.5) + v3.get(i + 1, 0.5)) / 2, outcome=oc))
        con.close(); out[db] = res
    return out


def feats():
    """Per question: the stored features plus the added groups scored by the same checkpoint."""
    import bird_eval as BE, detector as D, unified as U, group_rel as GR, joint as J
    R = BE.rows(); F0 = pickle.load(open(BE.OUT, "rb")); JA = judged_added(); F = {}
    for db in sorted({r["db"] for r in R}):
        qs = sorted({r["q"] for r in R if r["db"] == db}); d = D.Detector(db); base = list(d.groups); new = []
        for g in JA.get(db, []):
            cm = [d.cls.get(m, m) for m in g["members"]]
            if len(set(cm)) < len(cm):
                continue
            new.append(dict(members=g["members"], kind=g["kind"], phrases=g.get("phrases", []), text=GR.group_text(g), raw=g["raw"],
                            per=[U.member_atoms([m], d.atoms) for m in cm], outcome=g["outcome"], builds=g["builds"]))
        d.groups = new; d.triggers = []
        fs = d.features(qs) if new else [dict(groups=[]) for _ in qs]
        top = sorted([g["raw"] for g in base + new], reverse=True)[:3]; top = max(float(np.mean(top)), 0.05) if top else 1.0
        for q, f in zip(qs, fs):
            for g, n in zip(f["groups"], new):
                g["outcome"] = n["outcome"]; g["builds"] = n["builds"]
            F[db, q] = dict(F0[db, q], added=f["groups"], top_union=top)
        print(db, len(qs), "questions,", len(new), "added groups", flush=True); pickle.dump(F, open(OUT, "wb"))


def report():
    import bird_fa as BF, curve as C, unified as U, rebuild as RB
    R, F0, info, ev, dbs, FE, GP = BF.load(); F = pickle.load(open(OUT, "rb")); JA = judged_added()
    n = collections.Counter()
    for db, gs in JA.items():
        for g in gs:
            n["added"] += 1; n["active"] += g["outcome"] != "same"; n["in both new builds"] += g["builds"] == 2
    print("added groups:", dict(n))

    def score(r, mode, keep=lambda g: True):
        f = FE.cut(F[r["db"], r["q"]], r["db"], ("same",)); top = f["top"] if mode == "stored" else f["top_union"]
        z = max([t["open"] for t in f["triggers"]], default=0.0); gs = list(f["groups"]) + ([g for g in f["added"] if g["outcome"] != "same" and keep(g)] if mode != "stored" else [])
        for g in gs:
            o = (g["po"] + min(U.relevance(g), U.entropy(np.array(g["e"]), np.array(g["xm"]), U.TAU))) / 2
            if g["s1"] / top >= .5:
                z = max(z, o)
        return z >= .5
    dev = [r for r in R if r["src"] == "bird dev"]; amb = [r for r in R if r["src"] == "written" and r["label"]]; clr = [r for r in R if r["src"] == "written" and not r["label"]]
    print(f"{'':44s} {'BIRD dev flagged':>17s} {'written recall':>15s} {'written FA':>11s}")
    for name, mode, keep in (("stored build", "stored", None), ("union of three builds", "union", lambda g: True),
                             ("union, added groups found by both new builds", "union", lambda g: g["builds"] == 2)):
        a = [sum(score(r, mode, keep) if keep else score(r, mode) for r in rs) for rs in (dev, amb, clr)]
        print(f"{name:44s} {100 * a[0] / len(dev):16.1f}% {a[1]:9d}/{len(amb)} {a[2]:8d}/{len(clr)}")
    strong = collections.Counter()
    for (db, q), f in F.items():
        strong[db] = sum(g["s1"] / f["top_union"] >= .5 and g["outcome"] != "same" for g in f["added"])
    print("added groups that are strong and active, per database:", dict(strong), "total", sum(strong.values()))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
