"""Effect of the probe test (group_probes.py) on detection, from cached model outputs: groups whose members give the same
result on the database are removed before the fixed rule is applied.  No model is run.
    JOINT_TAG=G python filter_eval.py
Columns: no filter | drop "same" | drop "same" and "different, one empty".
"""
import collections, json, pickle
import numpy as np
import ambrosia as A, curve as C, detector as D, detector_eval as DE, eval_kinds as EK, unified as U
from vector_index import CACHE

R = json.load(open(CACHE / "group_probes.json"))
OUT = {db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in R.items()}
MODES = {"no filter": (), "drop same": ("same",), "drop same + one empty": ("same", "different, one empty")}


def cut(f, db, bad):
    if not bad or db not in OUT:
        return f
    og, ot = OUT[db]
    return dict(f, groups=[g for g in f["groups"] if og.get(tuple(g["members"])) not in bad], triggers=[t for t in f["triggers"] if ot.get(t["name"]) not in bad])


def line(name, rows):
    """rows: [(label, db, features, score function)]"""
    y = np.array([r[0] for r in rows], bool); s = f"{name:32s} n {len(y):5d} amb {int(y.sum()):4d}"
    for m, bad in MODES.items():
        z = np.array([fn(cut(f, db, bad)) for _, db, f, fn in rows]); a = C.at(y, z, 0.5)
        fa = 100 * float(np.mean(z[~y] >= .5)) if (~y).any() else float("nan")
        s += f" | {a[0]:5.1f}/{a[1]:5.1f} R{a[3]:3.0f} FA{fa:3.0f}"
    print(s, flush=True)


if __name__ == "__main__":
    print(f"{'':48s} | " + " | ".join(f"{m:22s}" for m in MODES) + "   (accuracy / F1, recall, false alarms on clear questions)")
    sp = json.load(open("ambrosia_split.json")); full = lambda f: D.score(f, True)
    for s in U.SPLITS:
        if not (CACHE / f"detfeats_{DE.TAG}_{s}.pkl").exists():
            continue
        F = DE.feats(s)
        for name, dbs in ([(s, None)] if s != "ambrosia-test" else [("ambrosia vague, dev half", set(sp["build"])), ("ambrosia vague, test half", set(sp["final"]))]):
            line(name, [(f["label"], f["db"], f, full) for f in F if dbs is None or f["db"] in dbs])
    rows = A.test_rows(types=("scope", "attachment"), split="few_shot_examples")
    F = EK.cached("scope_att", lambda: None)
    for typ, ok in EK.CHANNEL.items():
        fn = lambda f, ok=ok: max([t["open"] for t in f["triggers"] if ok(t)], default=0.0)
        line("ambrosia " + typ, [(r["label"], r["db"], F[(r["db"], r["question"])], fn) for r in rows if r["ambig_type"] == typ])
    g = json.load(open(CACHE / "trigdata_test.json")); F = EK.cached("gen", lambda: None)
    line("generated test dbs, any kind", [(r["label"] == "open", r["db"], F[(r["db"], r["q"])], full) for r in g])

    # layer-2 labels: an "open" question whose own group is not active on the data (probes give the same result) is clear
    def target(r):
        m = [x["outcome"] for x in R.get(r["db"], []) if sorted(x["members"]) == sorted(r["elements"]) and (x["kind"], x.get("slot")) == (r["kind"], r["slot"])]
        return m or [x["outcome"] for x in R.get(r["db"], []) if sorted(x["members"]) == sorted(r["elements"])]
    for name, bad in (("generated, labels by data (same)", ("same",)), ("generated, labels by data (+empty)", ("same", "different, one empty"))):
        line(name, [(r["label"] == "open" and (not target(r) or any(o not in bad for o in target(r))), r["db"], F[(r["db"], r["q"])], full) for r in g])
