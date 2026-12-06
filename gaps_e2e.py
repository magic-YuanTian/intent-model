"""Gap rules end to end on BIRD: the rule groups added by TRIG_GAPS=1 (triggers.gap_triggers), scored by one checkpoint.

The stored features (bird_feats_<TAG>.pkl, rules without TRIG_GAPS) are kept; the gap groups are scored on the same questions
and added.  A gap group counts when its probes differ (.cache/group_probes_bird_gaps.json), as for every other group.

    TRIG_GAPS=1 JOINT_TAG=<tag> python gaps_e2e.py feats      # GPU -> .cache/bird_feats_<TAG>_gaps.pkl
    TRIG_GAPS=2 GAPS_LEVEL=2 ... feats / GAPS_LEVEL=2 ... report   # also the grid rules ("all or one kind", "top one or top few")
    JOINT_TAG=<tag> python gaps_e2e.py report                 # stored rules against stored + gap rules
"""
import collections, json, pickle, sys
import numpy as np
import precise_compare as PC

FE, D, DE = PC.FE, PC.D, PC.DE
BASE = FE.CACHE / (f"bird_feats_{DE.TAG}.pkl" if DE.TAG != "G10" else "bird_feats.pkl")
import os
LEVEL = os.environ.get("GAPS_LEVEL", "1")                    # 2: with the grid rules of TRIG_GAPS=2 (own cache file)
OUT = FE.CACHE / f"bird_feats_{DE.TAG}_gaps{'' if LEVEL == '1' else LEVEL}.pkl"
PROBES = FE.CACHE / "group_probes_bird_gaps.json"


def feats():
    import bird_eval as BE, trigger_data as TD, triggers as TR
    assert str(TR.GAPS()) == LEVEL, "set TRIG_GAPS to the same value as GAPS_LEVEL (default 1)"
    R = BE.rows(); F0 = pickle.load(open(BASE, "rb")); P = json.load(open(PROBES)); F = {}
    for db in sorted({r["db"] for r in R}):
        qs = sorted({r["q"] for r in R if r["db"] == db}); d = D.Detector(db)
        oc = {g["name"]: g["outcome"] for g in P.get(db, [])}; have = {t["name"] for t in F0[db, qs[0]]["triggers"]}
        d.triggers = [t for t in d.triggers if t["name"] not in have]; d.groups = []
        for q, f in zip(qs, d.features(qs) if d.triggers else [dict(triggers=[]) for _ in qs]):
            F[db, q] = [dict(t, outcome=oc.get(t["name"], "unchecked")) for t in f["triggers"]]
        print(db, len(qs), "questions,", len(d.triggers), "gap groups", flush=True); pickle.dump(F, open(OUT, "wb"))


def report():
    import bird_eval as BE
    Fb = pickle.load(open(BASE, "rb")); G = pickle.load(open(OUT, "rb")); P = json.load(open(FE.CACHE / "group_probes_bird.json"))
    FE.OUT.update({db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in P.items()})
    R = BE.rows(); dev = [r for r in R if r["src"] == "bird dev"]; amb = [r for r in R if r["src"] == "written" and r["label"]]; clr = [r for r in R if r["src"] == "written" and not r["label"]]
    old = lambda r: D.score(FE.cut(Fb[r["db"], r["q"]], r["db"], ("same",)), True) >= .5
    gap = lambda r, keep=lambda t: True: any(t["open"] >= .5 and t["outcome"] != "same" and keep(t) for t in G[r["db"], r["q"]])
    n = collections.Counter(); seen = set()
    for (db, q), ts in G.items():
        if db not in seen:
            seen.add(db); n["gap groups"] += len(ts); n["active"] += sum(t["outcome"] != "same" for t in ts)
    print(f"checkpoint {DE.TAG} | {dict(n)} in {len(seen)} databases")
    print(f"{'':40s} {'BIRD dev flagged':>17s} {'written recall':>15s} {'written FA':>11s}")
    for name, z in (("stored rules", old), ("stored + gap rules", lambda r: old(r) or gap(r))):
        print(f"{name:40s} {100 * np.mean([z(r) for r in dev]):16.1f}% {sum(map(z, amb)):9d}/{len(amb)} {sum(map(z, clr)):8d}/{len(clr)}")
    ty = lambda t: "rows or distinct" if " - " in t["name"] else " ".join(t["name"].split()[:3])
    print("by type of gap rule (each alone, added to the stored rules):")
    for k in sorted({ty(t) for ts in G.values() for t in ts}):
        z = lambda r: old(r) or gap(r, lambda t: ty(t) == k)
        fires = sum(gap(r, lambda t: ty(t) == k) for r in dev)
        print(f"   {k:37s} {100 * np.mean([z(r) for r in dev]):16.1f}% {sum(map(z, amb)):9d}/{len(amb)} {sum(map(z, clr)):8d}/{len(clr)}   fires on {fires} dev questions")
    kinds = collections.Counter()
    for r in amb:
        kinds[r.get("kind", "?"), old(r), old(r) or gap(r)] += 1
    print("written ambiguous by kind (kind, flagged before, flagged after):", sorted(kinds.items(), key=str))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
