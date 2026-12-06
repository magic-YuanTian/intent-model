"""Evaluate the one-model detector on every benchmark split.  Columns: element groups only (the rule used so
far) and groups + triggers.  env JOINT_TAG / JOINT_SEED choose the checkpoint; features are cached per split.
    python detector_eval.py [split ...]"""
import collections, json, os, pickle, sys
import numpy as np
import curve as C, detector as D, unified as U
from vector_index import CACHE

TAG = f"{os.environ.get('JOINT_TAG', '')}{D.SEED}{os.environ.get('DET_TAG', '')}"


def feats(split):
    p = CACHE / f"detfeats_{TAG}_{split}.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    rows = U.SPLITS[split]()
    by = collections.defaultdict(list)
    for r in rows:
        by[r["db"]].append(r)
    out = []
    for n, rs in by.items():
        qs = list(dict.fromkeys(r["q"] for r in rs))
        F = dict(zip(qs, D.Detector(n).features(qs)))
        out += [dict(F[r["q"]], label=bool(r["label"])) for r in rs]
    pickle.dump(out, open(p, "wb"))
    return out


if __name__ == "__main__":
    sp = json.load(open("ambrosia_split.json"))
    for s in sys.argv[1:] or list(U.SPLITS):
        F = feats(s)
        parts = [(s, None)] if s != "ambrosia-test" else [("ambrosia dev half", set(sp["build"])), ("ambrosia test half", set(sp["final"]))]
        for name, dbs in parts:
            Fs = [f for f in F if dbs is None or f["db"] in dbs]
            y = np.array([f["label"] for f in Fs]); line = f"{name:19s} n {len(Fs):5d}"
            for nm, tr in (("groups", False), ("groups+triggers", True)):
                z = np.array([D.score(f, tr) for f in Fs]); a = C.at(y, z, 0.5)
                line += f" | {nm}: {a[0]:.1f}/{a[1]:.1f} P{a[2]:.0f} R{a[3]:.0f} AUC {100 * C.auroc(y, z):.1f}"
            fired = collections.Counter(t["kind"] + " " + t["name"].split(" ")[0] for f in Fs if not f["label"] for t in f["triggers"] if t["open"] >= .5)
            print(line + "  | triggers firing on clear questions: " + str(fired.most_common(4)), flush=True)
