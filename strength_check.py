"""Which word groups count as strong: other rules on the same two cached judges (free: no LLM, no GPU).

The fixed rule lets a word group fire when min(open, strength) >= 0.5, strength = judged strength / database scale
(the detector stores one judged strength per group: s1 == s3).  Here the open part is unchanged and only the strength
part is replaced.  The probe filter is applied on BIRD only (AmbiQT's duplicated columns return the same rows by construction).

    python -I strength_check.py rules          # other strength rules on the two cached judges
    python -I strength_check.py third          # the same with a third judge (task strength_rejudge), after ingest
"""
import collections, json, sys
import numpy as np
from vector_index import CACHE

BAD = ("same",)
THIRD = CACHE / "strength_third_bird.json"


def sets():
    """[(name, [(label, db, feature)])] and the probe-filter module."""
    import bird_fa as BF, unified as U, detector_eval as DE
    R, F, info, ev, dbs, FE, GP = BF.load()
    S = [("BIRD dev (clear)", [(False, r["db"], F[r["db"], r["q"]]) for r in R if r["src"] == "bird dev"]),
         ("BIRD written", [(r["label"], r["db"], F[r["db"], r["q"]]) for r in R if r["src"] == "written"])]
    for s in U.SPLITS:
        if (CACHE / f"detfeats_{DE.TAG}_{s}.pkl").exists():
            S.append((s, [(f["label"], f["db"], f) for f in DE.feats(s)]))
    return S, FE


def ranks(S):
    """db -> {members: rank of the group by mean of the two judges (0 = strongest)}."""
    out = {}
    for _, rs in S:
        for _, db, f in rs:
            if db not in out:
                gs = sorted(f["groups"], key=lambda g: -(g["s1"] + g["s3"]))
                out[db] = {tuple(g["members"]): i for i, g in enumerate(gs)}
    return out


def table(S, FE, rules):
    import unified as U
    print(f"{'':44s} " + " ".join(f"{n[:20]:>22s}" for n, _ in S))
    print(f"{'strength rule':44s} " + " ".join(f"{'recall / false alarms':>22s}" for _ in S))
    for name, fn in rules.items():
        row = []
        for _, rs in S:
            tp = fp = na = nc = 0
            for y, db, f0 in rs:
                f = FE.cut(f0, db, BAD) if db.startswith("bird__") else f0; z = max([t["open"] for t in f["triggers"]], default=0.0)
                for g in f["groups"]:
                    o = (g["po"] + min(U.relevance(g), U.entropy(np.array(g["e"]), np.array(g["xm"]), U.TAU))) / 2
                    if fn(g, f, db):
                        z = max(z, o)
                z = z >= .5; na += y; nc += not y; tp += z and y; fp += z and not y
            row.append(f"{(f'{100 * tp / na:3.0f}%' if na else '  - '):>10s} / {100 * fp / max(nc, 1):4.1f}%   ")
        print(f"{name:44s} " + " ".join(f"{x:>22s}" for x in row))


def rules():
    S, FE = sets(); rk = ranks(S)
    m = lambda g: (g["s1"] + g["s3"]) / 2
    R = {"current: mean / database scale >= 0.5": lambda g, f, db: m(g) / f["top"] >= .5}
    for t in (.6, .7, .8, .9):
        R[f"mean / database scale >= {t}"] = lambda g, f, db, t=t: m(g) / f["top"] >= t
    for t in (.5, .7):
        R[f"mean >= {t}, no database scale"] = lambda g, f, db, t=t: m(g) >= t
    for k in (3, 5, 10, 20):
        R[f"current, at most {k} strongest per database"] = lambda g, f, db, k=k: m(g) / f["top"] >= .5 and rk[db][tuple(g["members"])] < k
    R["no word groups (rule groups only)"] = lambda g, f, db: False
    table(S, FE, R)
    n = collections.Counter()
    for db, d in rk.items():
        if db.startswith("bird__"):
            n["groups"] += len(d)
    print("BIRD word groups:", n["groups"], "in", sum(db.startswith("bird__") for db in rk), "databases")


def third():
    T = json.load(open(THIRD)); S, FE = sets(); S = S[:2]
    m = lambda g: (g["s1"] + g["s3"]) / 2
    t3 = lambda g, db: T.get(db, {}).get("|".join(sorted(g["members"])))
    seen = {};
    for _, rs in S:
        for _, db, f in rs:
            seen.setdefault(db, f)
    a = [(m(g) / f["top"] >= .5, t3(g, db)) for db, f in seen.items() for g in f["groups"] if t3(g, db) is not None]
    old = np.array([x for x, _ in a]); new = np.array([y for _, y in a]) >= .5
    print(f"{len(a)} word groups with a third judgement | strong before {old.sum()} | third judge >= 0.5: {new.sum()} | "
          f"both {int((old & new).sum())} | strong before, third judge says no {int((old & ~new).sum())} | weak before, third says yes {int((~old & new).sum())}")
    R = {"current: mean / database scale >= 0.5": lambda g, f, db: m(g) / f["top"] >= .5,
         "current and third judge >= 0.5": lambda g, f, db: m(g) / f["top"] >= .5 and (t3(g, db) or 0) >= .5,
         "third judge >= 0.5 only": lambda g, f, db: (t3(g, db) or 0) >= .5,
         "mean of stored and third >= 0.5, no scale": lambda g, f, db: (m(g) + (t3(g, db) or 0)) / 2 >= .5}
    table(S, FE, R)


def export():
    """One job per BIRD database: the relation judge (verify3.PROMPT) asked again on every word group."""
    import offline_llm as OL, verify3 as V3
    from base_intents import load_database
    from pipeline import schema_text
    P = json.load(open(CACHE / "group_probes_bird.json")); jobs = {}; order = {}
    for db in sorted(P):
        gs = V3.judged(db); schema, fks = schema_text(load_database(db))
        order[db] = ["|".join(sorted(g["members"])) for g in gs]
        jobs[db] = V3.PROMPT.format(db=db, schema=schema, fks=fks, groups="\n".join(f"{i + 1}. {g['kind']}: {', '.join(g['members'])}" for i, g in enumerate(gs)))
    json.dump(order, open(CACHE / "strength_rejudge_order.json", "w"))
    print(OL.export("strength_rejudge", jobs), "jobs,", sum(map(len, order.values())), "groups,", sum(map(len, jobs.values())) // 4, "tokens of prompt (approx.)")


def ingest():
    """-> THIRD: db -> {group key: P(duplicates) + P(alternatives)}; prints agreement with the stored second judge."""
    import offline_llm as OL, verify3 as V3
    order = json.load(open(CACHE / "strength_rejudge_order.json")); A = OL.collect("strength_rejudge"); T = {}; a = []
    for db, keys in order.items():
        old = {"|".join(sorted(g["members"])): g["strength"] for g in V3.judged(db)}; T[db] = {}
        for x in (A.get(db) or {}).get("groups", []):
            try:
                p = [max(float(x.get(k, 0)), 0.0) for k in V3.KEYS]; k = keys[int(x["n"]) - 1]
                T[db][k] = (p[0] + p[1]) / (sum(p) or 1.0); a.append((old[k], T[db][k]))
            except Exception:
                pass
    json.dump(T, open(THIRD, "w"), indent=1); a = np.array(a)
    print(f"{len(a)} groups judged again | same side of 0.5: {100 * ((a[:, 0] >= .5) == (a[:, 1] >= .5)).mean():.0f}% | "
          f"correlation {np.corrcoef(a.T)[0, 1]:.2f} | mean abs difference {np.abs(a[:, 0] - a[:, 1]).mean():.2f} | "
          f">= 0.5 before {int((a[:, 0] >= .5).sum())}, again {int((a[:, 1] >= .5).sum())}")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
