"""Is the ambiguity score consistent under programmatic edits of the question?  (BIRD written questions; never used in training)

Each written ambiguous question comes with its readings in words.  Two edits, both by string operations only:
  clarify   q -> q + " Here I mean: <reading>."        one constraint added: the score must drop
  ladder    m ambiguous questions of one database joined into one request; a subset of the parts carries its clarification.
            The content is the same at every level; level k has k parts left open.  The score must rise with k.

    TRIG_GAPS=1 JOINT_TAG=<tag> python score_edits.py run [triples per database]   # model inference (CPU works) -> .cache/score_edits_<TAG>.pkl
    JOINT_TAG=<tag> python score_edits.py report
"""
import collections, itertools, json, pickle, random, sys
import numpy as np
import ambiguity_score as AS

FE, D, DE = AS.FE, AS.D, AS.DE
OUT = FE.CACHE / f"score_edits_{DE.TAG}.pkl"
M = 3
clar = lambda r, i: f"{r['q']} Here I mean: {r['readings'][i].rstrip('.')}."
join = lambda parts: " ".join(f"({chr(97 + i)}) {p}" for i, p in enumerate(parts))


def items():
    import site_coverage as SC
    by = collections.defaultdict(list)
    for r in SC.questions("bird"):
        if r["label"] and len(r["readings"]) >= 2:
            by[r["db"]].append(r)
    return by


def plan(n_tri):
    """{db: [(kind, key, text)]}: the question alone, each clarification, and every subset of each sampled triple."""
    P = {}
    for db, rs in sorted(items().items()):
        rows = []; rng = random.Random(db)
        for j, r in enumerate(rs):
            rows.append(("alone", (j,), r["q"]))
            rows += [("clarified", (j, i), clar(r, i)) for i in range(len(r["readings"]))]
        tris = list(itertools.combinations(range(len(rs)), M)); rng.shuffle(tris)
        for tri in tris[:n_tri]:
            for open_ in itertools.product((0, 1), repeat=M):
                rows.append(("ladder", (tri, open_), join([rs[j]["q"] if o else clar(rs[j], 0) for j, o in zip(tri, open_)])))
        P[db] = rows
    return P


def run(n_tri="2"):
    P = plan(int(n_tri)); F = pickle.load(open(OUT, "rb")) if OUT.exists() else {}
    for db, rows in P.items():
        qs = [t for _, _, t in rows if (db, t) not in F]
        if qs:
            d = D.Detector(db)
            F.update({(db, q): f for q, f in zip(qs, d.features(list(dict.fromkeys(qs))))}); pickle.dump(F, open(OUT, "wb"))
        print(db, len(rows), "texts", flush=True)
    pickle.dump(dict(F, __plan__=P), open(OUT, "wb"))


def _cut(F, db, q, O):
    f = FE.cut(F[db, q], db, ("same",))
    return dict(f, triggers=[t for t in f["triggers"] if not t["name"].startswith("latest or all") and O.get((db, t["name"])) != "same"])


def report():
    F = pickle.load(open(OUT, "rb")); P = F.pop("__plan__")
    B = json.load(open(FE.CACHE / "group_probes_bird.json")); G = json.load(open(FE.CACHE / "group_probes_bird_gaps.json"))
    FE.OUT.update({db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in B.items()})
    O = {(db, g["name"]): g["outcome"] for db, gs in G.items() for g in gs}
    S = {h: {(db, t): AS.score(_cut(F, db, t, O), h) for db, rows in P.items() for _, _, t in rows} for h in AS.HOW}
    print(f"checkpoint {DE.TAG}\n\n1. clarify: the question alone against the same question with one reading stated")
    for h in AS.HOW:
        alone = {(db, k[0]): S[h][db, t] for db, rows in P.items() for kind, k, t in rows if kind == "alone"}
        d = np.array([alone[db, k[0]] - S[h][db, t] for db, rows in P.items() for kind, k, t in rows if kind == "clarified"])
        dd = np.array([alone[db, k[0]] - S[h][db, t] for db, rows in P.items() for kind, k, t in rows if kind == "clarified" and S["max"][db, P[db][[x[1] for x in P[db]].index((k[0],))][2]] >= .5])
        print(f"   {h:4s} pairs {len(d):4d}: lower {100 * np.mean(d > 0):5.1f}%  same {100 * np.mean(d == 0):4.1f}%  higher {100 * np.mean(d < 0):5.1f}%  mean drop {d.mean():.3f}"
              f" | detected questions only ({len(dd)} pairs): lower {100 * np.mean(dd > 0):5.1f}%  mean drop {dd.mean():.3f}")
    al = [S["max"][db, t] for db, rows in P.items() for kind, k, t in rows if kind == "alone"]; cl = [S["max"][db, t] for db, rows in P.items() for kind, k, t in rows if kind == "clarified"]
    print(f"   flagged at 0.5: alone {100 * np.mean(np.array(al) >= .5):.1f}% of {len(al)}, clarified {100 * np.mean(np.array(cl) >= .5):.1f}% of {len(cl)}")
    print(f"\n2. ladder: {M} questions in one request, k of them left open (same content at every level)")
    print(f"   {'':5s} " + " ".join(f"{'k=' + str(k):>8s}" for k in range(M + 1)) + "   Spearman with k   steps that go up / stay / go down (one more part opened)")
    for h in AS.HOW:
        lev = collections.defaultdict(list); rho = []; step = collections.Counter()
        for db, rows in P.items():
            tri = collections.defaultdict(dict)
            for kind, k, t in rows:
                if kind == "ladder":
                    tri[k[0]][k[1]] = S[h][db, t]; lev[sum(k[1])].append(S[h][db, t])
            for T in tri.values():
                ks = [sum(o) for o in T]; v = list(T.values())
                if np.std(v) > 0:
                    rk = lambda x: np.argsort(np.argsort(x)); rho.append(np.corrcoef(rk(ks) + 0.0, rk(v) + 0.0)[0, 1])
                for o in T:
                    for i in range(M):
                        if not o[i]:
                            d = T[o[:i] + (1,) + o[i + 1:]] - T[o]; step["up" if d > 1e-6 else "down" if d < -1e-6 else "same"] += 1
        n = sum(step.values())
        print(f"   {h:5s} " + " ".join(f"{np.mean(lev[k]):8.3f}" for k in range(M + 1)) + f"   {np.mean(rho):.3f} (n {len(rho)})        {100 * step['up'] / n:.0f}% / {100 * step['same'] / n:.0f}% / {100 * step['down'] / n:.0f}%  of {n}")
    print("   flagged at 0.5 (max) by level: " + "  ".join(f"k={k}: {100 * np.mean(np.array(v) >= .5):.0f}%" for k, v in sorted((k, [S['max'][db, t] for db, rows in P.items() for kind, kk, t in rows if kind == 'ladder' and sum(kk[1]) == k]) for k in range(M + 1))))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
