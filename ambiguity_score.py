"""The ambiguity score of a question and what it is made of; is the score accurate and consistent?  (cached features only)

A question gets one value p per exclusive group of its database (word group: min(open, strength); rule group: P(open)).
    components(f)   every group with p >= FLOOR: name, kind, readings, p, share (p / sum of p)
    score(f, how)   "max"   the largest p (the detection rule thresholds this at 0.5)
                    "or"    1 - prod(1 - p): the probability that at least one decision is open, groups taken as independent
                    "sum"   the expected number of open decisions

    JOINT_TAG=<tag> python ambiguity_score.py accuracy      # AUROC, Brier, calibration error and reliability per data set
    JOINT_TAG=<tag> python ambiguity_score.py calibrate     # monotone map fitted on the dev sets, measured on the test sets
    JOINT_TAG=<tag> python ambiguity_score.py pairs         # AMBROSIA: each ambiguous question against its own clear rewrites
    JOINT_TAG=<tag> python ambiguity_score.py show <split> [n]   # worked examples with components
"""
import collections, json, pickle, sys
import numpy as np
import precise_compare as PC
import triggers as TR

FE, A, D, DE, EK = PC.FE, PC.A, PC.D, PC.DE, PC.EK
FLOOR = 0.10
HOW = ("max", "or", "sum")


def components(f, floor=FLOOR):
    import curve as C
    out = [dict(name=" | ".join(g["members"]), kind="E", readings=g["members"], p=float(min(s["open"], s["strength"])), source="word group")
           for g, s in zip(f["groups"], C.all_groups(f))]
    out += [dict(name=t["name"], kind=t["kind"], readings=t["readings"], p=float(t["open"]), source="rule") for t in TR.current(f)]
    out = sorted((c for c in out if c["p"] >= floor), key=lambda c: -c["p"]); tot = sum(c["p"] for c in out)
    for c in out:
        c["share"] = c["p"] / tot
    return out


def score(f, how="max", floor=0.0):
    p = np.array([c["p"] for c in components(f, floor)])
    if not len(p):
        return 0.0
    return float(p.max() if how == "max" else 1 - np.prod(1 - p) if how == "or" else p.sum())


def sets():
    """{name: [(label, features, pair key or None)]}; the pair key is (database, the ambiguous question a row belongs to)."""
    out = {}; F = PC.test_feats(); T = A.test_rows(types=("scope", "attachment", "vague"), split="test")
    pk = {(r["db"], r["question"]): (r["db"], r["ambig_question"]) for r in T}
    rows = [(r["ambig_type"], bool(r["label"]), F[r["db"], r["question"]], pk[r["db"], r["question"]]) for r in T
            if r["ambig_type"] != "vague" and (r["db"], r["question"]) in F]
    rows += [("vague", bool(x["label"]), x, pk.get((x["db"], x["q"]))) for x in DE.feats("ambrosia-test")]
    out["AMBROSIA test"] = [r[1:] for r in rows]
    for t in ("attachment", "scope", "vague"):
        out["   " + t] = [r[1:] for r in rows if r[0] == t]
    for s in ("ambiqt-heldout", "ambiqt-tables"):
        out[s] = [(bool(x["label"]), x, None) for x in DE.feats(s)]
    p = FE.CACHE / (f"bird_feats_{DE.TAG}.pkl" if DE.TAG != "G10" else "bird_feats.pkl")
    if p.exists():
        import bird_eval as BE
        Fb = pickle.load(open(p, "rb")); P = json.load(open(FE.CACHE / "group_probes_bird.json"))
        FE.OUT.update({db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in P.items()})
        out["BIRD written"] = [(bool(r["label"]), FE.cut(Fb[r["db"], r["q"]], r["db"], ("same",)), None) for r in BE.rows() if r["src"] == "written"]
    return out


def ece(y, s, bins=10):
    b = np.minimum((s * bins).astype(int), bins - 1)
    return float(sum((b == i).mean() * abs(y[b == i].mean() - s[b == i].mean()) for i in range(bins) if (b == i).any()))


def accuracy():
    import curve as C
    S = sets(); print(f"checkpoint {DE.TAG}\n{'':18s} {'n':>5s} {'amb':>5s} | " + " | ".join(f"{h + ': AUROC Brier  ECE':>24s}" for h in ("max", "or")) + " | open decisions per question (p>=.5): clear, ambiguous")
    for name, rows in S.items():
        y = np.array([r[0] for r in rows]); line = f"{name:18s} {len(y):5d} {int(y.sum()):5d} |"
        for h in ("max", "or"):
            s = np.array([score(r[1], h) for r in rows]); line += f" {C.auroc(y, s):13.3f} {np.mean((s - y) ** 2):5.3f} {ece(y, s):5.3f} |"
        k = np.array([sum(c["p"] >= .5 for c in components(r[1])) for r in rows])
        print(line + f" {k[~y].mean():.2f}, {k[y].mean():.2f}")
    rows = S["AMBROSIA test"]; y = np.array([r[0] for r in rows])
    print("\nreliability on AMBROSIA test: questions whose score falls in the bin, and the share of them that is ambiguous")
    for h in ("max", "or"):
        s = np.array([score(r[1], h) for r in rows]); b = np.minimum((s * 5).astype(int), 4)
        print(f"   {h:4s} " + "  ".join(f"[{i / 5:.1f},{(i + 1) / 5:.1f}) n {int((b == i).sum()):4d} amb {100 * y[b == i].mean() if (b == i).any() else 0:3.0f}%" for i in range(5)))


def calibrate():
    """Map the score to a probability with a monotone step function fitted on the two dev sets (isotonic regression,
    pool-adjacent-violators), then measure it on the test sets.  The map is monotone, so ranking (AUROC) and the 0.5 rule on
    the raw score are untouched; only the number shown to the user changes."""
    dev = [(bool(x["label"]), score(x)) for s in ("ambrosia-dev", "ambiqt-dev") for x in DE.feats(s)]
    xs = np.array([s for _, s in dev]); ys = np.array([y for y, _ in dev], float); o = np.argsort(xs); xs, ys = xs[o], ys[o]
    blocks = [[y, 1, x] for x, y in zip(xs, ys)]; st = []                      # value sum, weight, right edge
    for b in blocks:
        st.append(b)
        while len(st) > 1 and st[-2][0] / st[-2][1] >= st[-1][0] / st[-1][1]:
            a = st.pop(); st[-1] = [st[-1][0] + a[0], st[-1][1] + a[1], a[2]]
    edges = np.array([b[2] for b in st]); vals = np.array([b[0] / b[1] for b in st])
    f = lambda s: vals[np.minimum(np.searchsorted(edges, s, side="left"), len(vals) - 1)]
    json.dump(dict(edges=edges.tolist(), values=vals.tolist()), open(FE.CACHE / f"score_calibration_{DE.TAG}.json", "w"))
    print(f"checkpoint {DE.TAG}   fitted on {len(dev)} dev questions ({int(ys.sum())} ambiguous), {len(vals)} steps: " + "  ".join(f"<= {e:.2f}: {v:.2f}" for e, v in zip(edges, vals)))
    print(f"{'':18s} {'n':>5s} {'amb':>5s} | raw score: Brier   ECE | calibrated: Brier   ECE | calibrated score of clear, ambiguous questions")
    for name, rows in sets().items():
        y = np.array([r[0] for r in rows]); s = np.array([score(r[1]) for r in rows]); c = f(s)
        print(f"{name:18s} {len(y):5d} {int(y.sum()):5d} | {np.mean((s - y) ** 2):16.3f} {ece(y, s):5.3f} | {np.mean((c - y) ** 2):17.3f} {ece(y, c):5.3f} | {c[~y].mean():.2f}, {c[y].mean():.2f}")


def pairs():
    """Constraint added by the benchmark's own rewrite: the ambiguous question must score above each of its clear rewrites."""
    S = sets()
    print(f"checkpoint {DE.TAG}\n{'':14s} {'pairs':>6s} | " + " | ".join(f"{h + ': ordered  mean drop':>24s}" for h in HOW) + " | ambiguous question above ALL its rewrites (max)")
    for name in ("AMBROSIA test", "   attachment", "   scope", "   vague"):
        amb, clr = {}, collections.defaultdict(list)
        for y, f, k in S[name]:
            if k:
                (amb.__setitem__(k, f) if y else clr[k].append(f))
        P = [(amb[k], c) for k in amb for c in clr.get(k, [])]; line = f"{name:14s} {len(P):6d} |"
        for h in HOW:
            d = np.array([score(a, h) - score(c, h) for a, c in P]); line += f" {100 * (np.mean(d > 0) + .5 * np.mean(d == 0)):13.1f}% {d.mean():9.3f} |"
        al = [all(score(amb[k], "max") > score(c, "max") for c in clr[k]) for k in amb if clr.get(k)]
        print(line + f" {100 * np.mean(al):.1f}% of {len(al)}")


def show(split="BIRD written", n="6"):
    rows = sets()[split]; rng = np.random.RandomState(0)
    for i in rng.permutation(len(rows))[:int(n)]:
        y, f, _ = rows[i]; cs = components(f)
        print(f"\n[{'ambiguous' if y else 'clear'}] {f['q']}\n   score: max {score(f, 'max'):.2f}  or {score(f, 'or'):.2f}  expected open decisions {score(f, 'sum'):.2f}")
        for c in cs[:5]:
            print(f"   {c['p']:.2f}  {100 * c['share']:3.0f}%  {c['kind']} {c['name'][:60]} :: {' / '.join(map(str, c['readings']))[:110]}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
