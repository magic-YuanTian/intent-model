"""Can the flag rate of a database be estimated when its intent space is built, from the number and type of its groups?

Per group type, the fire rate per (clear question, group) pair is measured on one set of databases; for another database the
expected share of flagged clear questions is 1 - prod over types (1 - rate)^count.  No LLM, no GPU; cached outputs of checkpoint G10.
    JOINT_TAG=G python flag_estimate.py
"""
import collections, json, pickle
import numpy as np
import bird_eval as BE, curve as C, detector_eval as DE, filter_eval as FE, unified as U
from vector_index import CACHE

BAD = ("same",)


def typ(t):
    return f'{t["kind"]} {t["slot"]}: ' + t["name"].split(" on ")[0].split(" - ")[0].split(" in ")[0].split('"')[0].strip()[:18]


def per_db():
    """{(source, db): (n questions, {type: (groups, firings)}, observed flag rate)} on clear questions, probe filter on."""
    P = json.load(open(CACHE / "group_probes_bird.json"))
    FE.OUT.update({db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in P.items()})
    F = pickle.load(open(BE.OUT, "rb")); rows = [("bird", r["db"], F[r["db"], r["q"]]) for r in BE.rows() if r["src"] == "bird dev"]
    for s in U.SPLITS:
        if (CACHE / f"detfeats_{DE.TAG}_{s}.pkl").exists():
            rows += [("spider", f["db"], f) for f in DE.feats(s) if not f["label"]]
    acc = {}
    for src, db, f0 in rows:
        f = FE.cut(f0, db, BAD); a = acc.setdefault((src, db), [0, collections.defaultdict(lambda: [0, 0]), 0, 0]); fl = False
        for d in C.all_groups(f):
            k = "word group, strong" if d["strength"] >= .5 else "word group, weak"; a[1][k][0] += 1; x = min(d["open"], d["strength"]) >= .5; a[1][k][1] += x; fl |= x
        for t in f["triggers"]:
            k = typ(t); a[1][k][0] += 1; x = t["open"] >= .5; a[1][k][1] += x; fl |= x
        a[0] += 1; a[2] += fl
    return {k: (a[0], {t: (g / a[0], h) for t, (g, h) in a[1].items()}, a[2] / a[0]) for k, a in acc.items() if a[0] >= 20}


def rates(D, keys):
    g = collections.Counter(); h = collections.Counter()
    for k in keys:
        n, ty, _ = D[k]
        for t, (cnt, fires) in ty.items():
            g[t] += cnt * n; h[t] += fires
    tot = sum(h.values()) / max(sum(g.values()), 1)
    return {t: h[t] / g[t] for t in g}, tot


def predict(D, k, r, default):
    return 1 - float(np.prod([(1 - r.get(t, default)) ** cnt for t, (cnt, _) in D[k][1].items()]))


def main():
    D = per_db(); srcs = sorted({s for s, _ in D})
    print(f"{len(D)} databases with 20+ clear questions: " + ", ".join(f"{s} {sum(k[0] == s for k in D)}" for s in srcs))
    for test in srcs:
        tr = [k for k in D if k[0] != test]; te = [k for k in D if k[0] == test]; r, tot = rates(D, tr)
        obs = np.array([D[k][2] for k in te]); n = np.array([sum(c for c, _ in D[k][1].values()) for k in te])
        by_type = np.array([predict(D, k, r, tot) for k in te]); by_count = 1 - (1 - tot) ** n; const = np.full(len(te), np.mean([D[k][2] for k in tr]))
        print(f"\nrates from the other source, tested on {test} ({len(te)} databases; observed mean flag rate {100 * obs.mean():.1f}%)")
        for name, p in (("same rate for every database", const), ("number of groups only", by_count), ("number of groups per type", by_type)):
            cor = np.corrcoef(p, obs)[0, 1] if p.std() > 0 else float("nan")
            print(f"   {name:30s} predicted mean {100 * p.mean():5.1f}% | mean abs error {100 * np.abs(p - obs).mean():5.1f} points | correlation {cor:5.2f}")
        if test == "bird":
            for k, o, p in sorted(zip(te, obs, by_type), key=lambda x: -x[1]):
                print(f"      {k[1][6:]:26s} groups {sum(c for c, _ in D[k][1].values()):5.0f}  observed {100 * o:5.1f}%  predicted {100 * p:5.1f}%")
    r, tot = rates(D, list(D)); g = collections.Counter()
    for k in D:
        for t, (cnt, _) in D[k][1].items():
            g[t] += cnt
    print("\nfire rate per (clear question, group) pair by type, all databases (types with 100+ groups in total)")
    for t in sorted(r, key=lambda t: -r[t]):
        if g[t] >= 100:
            print(f"   {t:34s} {100 * r[t]:5.2f}%   groups {g[t]:6.0f}")


if __name__ == "__main__":
    main()
