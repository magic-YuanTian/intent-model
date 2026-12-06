"""Score the questions of an evalset (evalset.py) with the fixed pipeline and print the results.
    python evalset_score.py <tag>
Databases here use the 'styled' catalogue, as in amb_dump.dump_ambrosia."""
import json, pickle, sys
import numpy as np
import structure, unified as U, curve as C, amb_score as A
from vector_index import CACHE


def built(name):
    """Offline construction exists for this database (groups and their strength)."""
    return (CACHE / f"groups_verify3_{name}.json").exists()


def dump(tag):
    path = CACHE / f"amb_dump_evalset_{tag}.pkl"
    if path.exists():
        return
    import xenc
    rows = [r for r in json.load(open(CACHE / f"evalset_{tag}.json"))["rows"] if built(r["db"])]
    out = {"dbs": []}
    for name in sorted({r["db"] for r in rows}):                 # local models only: cross-encoder logits X;
        sub = [r for r in rows if r["db"] == name]               # P (needs the embedding API) is left at zero
        atoms = [tuple(a) for a in xenc.Schema(name).atoms]
        X = xenc.score(name, [r["q"] for r in sub], tag=f"evalset_{tag}")
        out["dbs"].append(dict(name=name, atoms=atoms, P=np.zeros(X.shape, np.float32), X=X, W=None, qs=[(r["q"], "") for r in sub],
                               label=[r["label"] for r in sub], config=[r["src"] + ":" + r["type"] for r in sub]))
        print("scored", name, len(sub), flush=True)
    pickle.dump(out, open(path, "wb"), protocol=4)


local_score = C.our_score          # the main rule is local since 2026-11-27 (unified.relevance)


def main(tag):
    dump(tag)
    split = f"evalset_{tag}"
    U.SPLITS[split] = lambda: A.other_rows(split)
    F = U.features(split); U.add_database_scale(F); U.add_reading(F)
    rows = {(r["db"], r["q"]): r for r in json.load(open(CACHE / f"evalset_{tag}.json"))["rows"]}
    for f in F:
        f["row"] = rows[(f["db"], f["q"])]; f["score"] = local_score(f)
    def show(name, sel, lab):
        S = [f for f in F if sel(f)]
        if not S or len({lab(f) for f in S}) < 2:
            return
        y = np.array([lab(f) for f in S]); s = np.array([f["score"] for f in S]); a = C.at(y, s, 0.5)
        print(f"{name:58s} n {len(S):4d} amb {int(y.sum()):3d} | acc {a[0]:.1f} F1 {a[1]:.1f} P{a[2]:.0f} R{a[3]:.0f} AUROC {100 * C.auroc(y, s):.1f}")
    gen, bench = (lambda f: f["row"]["src"] == "gen"), (lambda f: f["row"]["src"] == "bench")
    agree = lambda f: f["row"]["blind"] == f["row"]["label"]
    show("generated, all, label as written", gen, lambda f: f["row"]["label"])
    show("generated, kept (blind annotator agrees)", lambda f: gen(f) and agree(f), lambda f: f["row"]["label"])
    show("benchmark questions, benchmark label", bench, lambda f: f["row"]["label"])
    show("benchmark questions, blind label", bench, lambda f: f["row"]["blind"])
    show("benchmark questions where both labels agree", lambda f: bench(f) and agree(f), lambda f: f["row"]["label"])
    for t in ("open", "one", "all", "plain"):
        S = [f for f in F if f["row"]["type"] == t]
        if S:
            print(f"  generated '{t}': {len(S)} questions, we flag {100 * np.mean([f['score'] >= .5 for f in S]):.0f}%")
    for k in sorted({f["row"].get("kind", "") for f in F} - {""}):
        o = [f for f in F if f["row"].get("kind") == k and f["row"]["type"] == "open" and f["row"]["blind"]]
        c = [f for f in F if f["row"].get("kind") == k and f["row"]["type"] != "open"]
        print(f"  kind {k}: open (kept) {len(o)}, we flag {sum(f['score'] >= .5 for f in o)}; resolved {len(c)}, we flag {sum(f['score'] >= .5 for f in c)}")
    fp = [f for f in F if bench(f) and not f["row"]["label"] and f["score"] >= .5]
    print(f"our false positives by the benchmark label: {len(fp)}; blind annotator calls {sum(f['row']['blind'] for f in fp)} of them ambiguous")
    return F


if __name__ == "__main__":
    main(sys.argv[1])
