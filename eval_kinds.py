"""Per-kind evaluation of the one-model detector (TAXONOMY.md).

A benchmark annotates one kind of ambiguity only, so each is scored with the matching channel of the
detector; other channels may fire on it for ambiguities the benchmark does not label.

    E, element groups     AmbiQT dev / held-out / tables, AMBROSIA vague (dev, our dev half, our test half)
    O, quantifier scope   AMBROSIA scope (few-shot split = our dev)        triggers "every ... through ..."
    O, attachment         AMBROSIA attachment (few-shot split = our dev)   triggers "kinds of ...", "condition on ..."
    all kinds             our generated test databases (trigger_data tag "test"), one row per kind

    python eval_kinds.py            # env JOINT_TAG / JOINT_SEED choose the checkpoint
"""
import collections, json, os, pickle
import numpy as np
import ambrosia as A, curve as C, detector as D, detector_eval as DE, unified as U
from vector_index import CACHE

CHANNEL = {"scope": lambda t: t["name"].startswith("every "),
           "attachment": lambda t: t["name"].startswith("kinds of") or t["name"].startswith("condition on")}


def cached(name, fn):
    seed = __import__("os").environ.get("JOINT_SEED", "10")                # one cache per checkpoint (tag and seed)
    p = CACHE / f"evalkinds_{DE.TAG}{'' if seed == '10' else 's' + seed}_{name}.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    v = fn(); pickle.dump(v, open(p, "wb")); return v


def feats(pairs):
    """[(db, question)] -> {(db, question): detector features}"""
    by = collections.defaultdict(list)
    for n, q in pairs:
        by[n].append(q)
    out = {}
    for n, qs in by.items():
        qs = list(dict.fromkeys(qs))
        out.update({(n, q): f for q, f in zip(qs, D.Detector(n).features(qs))})
    return out


def line(name, y, z):
    y, z = np.array(y, bool), np.array(z, float); a = C.at(y, z, 0.5)
    print(f"{name:34s} n {len(y):5d} amb {int(y.sum()):4d} | acc {a[0]:.1f} F1 {a[1]:.1f} P{a[2]:.0f} R{a[3]:.0f} AUROC {100 * C.auroc(y, z):.1f}", flush=True)


if __name__ == "__main__":
    sp = json.load(open("ambrosia_split.json"))
    print("== E: element groups")
    for s in U.SPLITS:
        F = DE.feats(s)
        for name, dbs in ([(s, None)] if s != "ambrosia-test" else [("ambrosia vague, our dev half", set(sp["build"])), ("ambrosia vague, our test half", set(sp["final"]))]):
            Fs = [f for f in F if dbs is None or f["db"] in dbs]
            line(name, [f["label"] for f in Fs], [D.score(f, False) for f in Fs])
    print("== O: AMBROSIA scope / attachment (few-shot split), matching triggers only")
    rows = A.test_rows(types=("scope", "attachment"), split="few_shot_examples")
    F = cached("scope_att", lambda: feats([(r["db"], r["question"]) for r in rows]))
    for typ, ok in CHANNEL.items():
        rs = [r for r in rows if r["ambig_type"] == typ]
        line(typ, [r["label"] for r in rs], [max([t["open"] for t in F[(r["db"], r["question"])]["triggers"] if ok(t)], default=0.0) for r in rs])
    print("== generated test databases, one channel per kind (a question is positive for the kind it was written open for)")
    g = json.load(open(CACHE / "trigdata_test.json"))
    F = cached("gen", lambda: feats([(r["db"], r["q"]) for r in g]))
    for k in "EOX":
        z = []
        for r in g:
            f = F[(r["db"], r["q"])]
            z.append(max([t["open"] for t in f["triggers"] if t["kind"] == k] + ([D.score(f, False)] if k == "E" else []), default=0.0))
        line(f"kind {k}", [r["label"] == "open" and r["kind"] == k for r in g], z)
    line("any kind", [r["label"] == "open" for r in g], [D.score(F[(r["db"], r["q"])], True) for r in g])
