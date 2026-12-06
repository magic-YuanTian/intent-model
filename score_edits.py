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
    O = _outcomes()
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


def _outcomes():
    B = json.load(open(FE.CACHE / "group_probes_bird.json")); G = json.load(open(FE.CACHE / "group_probes_bird_gaps.json"))
    FE.OUT.update({db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in B.items()})
    return {(db, g["name"]): g["outcome"] for db, gs in G.items() for g in gs}


def _own_plan(F, P, O):
    """For every detected question: its top decision, and the question followed by each reading of that decision (group text)."""
    import edit_rows as ER
    out = []
    for db, rows in P.items():
        for kind, k, t in rows:
            if kind != "alone":
                continue
            cs = AS.components(_cut(F, db, t, O), 0.0)
            if cs and cs[0]["p"] >= .5:
                out += [(db, t, cs[0]["name"], f"{t} Here I mean: {ER.say(str(r))}.") for r in cs[0]["readings"][:3]]
    return out


def own():
    """Model inference for the texts of _own_plan (added to the same cache file)."""
    F = pickle.load(open(OUT, "rb")); P = F["__plan__"]; O = _outcomes(); by = collections.defaultdict(list)
    for db, _, _, t in _own_plan({k: v for k, v in F.items() if k != "__plan__"}, P, O):
        if (db, t) not in F:
            by[db].append(t)
    for db, qs in by.items():
        qs = list(dict.fromkeys(qs)); F.update({(db, q): f for q, f in zip(qs, D.Detector(db).features(qs))}); pickle.dump(F, open(OUT, "wb")); print(db, len(qs), "texts", flush=True)


def levels():
    """Consistency at two levels: the stated decision itself, and the question score (max).
    free text   the annotator's reading of the written question is stated (target = the top decision of the question alone)
    group text  a reading of the top decision, in the words of the group, is stated"""
    F = pickle.load(open(OUT, "rb")); P = F.pop("__plan__"); O = _outcomes()
    comp = lambda db, t: {c["name"]: c["p"] for c in AS.components(_cut(F, db, t, O), 0.0)}
    alone = {(db, k[0]): t for db, rows in P.items() for kind, k, t in rows if kind == "alone"}
    pairs = {"free text": [(db, alone[db, k[0]], None, t) for db, rows in P.items() for kind, k, t in rows if kind == "clarified"],
             "group text": [x for x in _own_plan(F, P, O) if (x[0], x[3]) in F]}
    print(f"checkpoint {DE.TAG}   detected questions only\n{'':11s} {'pairs':>5s} | stated decision: p alone -> stated, falls, below 0.5 | other decisions: best p alone -> stated, newly >= 0.5 | question score: lower, mean drop, still flagged")
    for name, ps in pairs.items():
        R = []
        for db, a, top, t in ps:
            ca, cc = comp(db, a), comp(db, t)
            if not ca or max(ca.values()) < .5:
                continue
            top = top or max(ca, key=ca.get)
            oa = max([v for n, v in ca.items() if n != top], default=0.0); oc = max([v for n, v in cc.items() if n != top], default=0.0)
            R.append((ca[top], cc.get(top, 0.0), oa, oc, max(ca.values()), max(cc.values(), default=0.0)))
        if not R:
            print(f"{name:11s} no pairs (run: score_edits.py own)"); continue
        a, c, oa, oc, sa, sc = np.array(R).T
        print(f"{name:11s} {len(R):5d} | {a.mean():.2f} -> {c.mean():.2f}, {100 * np.mean(c < a):3.0f}%, {100 * np.mean(c < .5):3.0f}%"
              f" | {oa.mean():.2f} -> {oc.mean():.2f}, {100 * np.mean((oc >= .5) & (oa < .5)):3.0f}%"
              f" | {100 * np.mean(sc < sa):3.0f}%, {np.mean(sa - sc):.3f}, {100 * np.mean(sc >= .5):3.0f}%")


def _texts(db):
    d = D.Detector(db)
    return {**{" | ".join(g["members"]): g["text"] for g in d.groups}, **{t["name"]: t["text"] for t in d.triggers}}


def settle():
    """The stated reading is read on its own, against each decision the question leaves open (no concatenation):
        p(decision | question, statement) = p(decision | question) * (1 - P(named | statement, decision))
    Statements: the annotator's reading (free text), a reading of the top decision in the words of the group (group text),
    and two controls that must NOT settle the top decision: the reading of another question of the same database, and a
    reading of another open decision of the same question.   -> .cache/score_settle_<TAG>.pkl"""
    import edit_rows as ER
    import joint as J
    F = pickle.load(open(OUT, "rb")); P = F.pop("__plan__"); O = _outcomes(); SP = FE.CACHE / f"score_settle_{DE.TAG}.pkl"
    N = pickle.load(open(SP, "rb")) if SP.exists() else {}
    rows = []                                                # (kind, db, question, decisions {name: p}, top, statement)
    for db, plan_rows in P.items():
        alone = {k[0]: t for kind, k, t in plan_rows if kind == "alone"}; st = {k: t.split(" Here I mean: ", 1)[1] for kind, k, t in plan_rows if kind == "clarified"}
        for j, q in alone.items():
            cs = AS.components(_cut(F, db, q, O), AS.FLOOR)
            if not cs or cs[0]["p"] < .5:
                continue
            ps = {c["name"]: c["p"] for c in cs}; top = cs[0]["name"]; others = sorted(k for k in alone if k != j)
            rows += [("free text", db, q, ps, top, s) for (jj, i), s in st.items() if jj == j]
            rows += [("group text", db, q, ps, top, ER.say(str(r)) + ".") for r in cs[0]["readings"][:3]]
            rows += [("control: other question", db, q, ps, top, st[others[(j + d) % len(others)], 0]) for d in (0, 1) if others]
            rows += [("control: other decision", db, q, ps, top, ER.say(str(r)) + ".") for c in cs[1:3] for r in c["readings"][:2]]
    for db in sorted({r[1] for r in rows}):
        need = sorted({(r[5], n) for r in rows if r[1] == db for n in r[3]} - {(s, n) for d, s, n in N if d == db})
        if need:
            T = _texts(db); pr = J.read_pairs([(s, T[n]) for s, n in need], D.SEED)
            N.update({(db, s, n): pr[i].tolist() for i, (s, n) in enumerate(need)}); pickle.dump(N, open(SP, "wb"))
        print(db, len(need), "pairs", flush=True)
    print(f"checkpoint {DE.TAG}   detected questions, decisions with p >= {AS.FLOOR}\n{'statement':24s} {'n':>4s} | top decision: P(named) by the statement, p before -> after, below 0.5 | question score: mean before -> after, still flagged")
    for kind in dict.fromkeys(r[0] for r in rows):
        R = []
        for _, db, q, ps, top, s in (r for r in rows if r[0] == kind):
            after = {n: p * (1 - N[db, s, n][1]) for n, p in ps.items()}
            R.append((N[db, s, top][1], ps[top], after[top], max(ps.values()), max(after.values())))
        nm, a, c, sa, sc = np.array(R).T
        print(f"{kind:24s} {len(R):4d} | {nm.mean():.2f}, {a.mean():.2f} -> {c.mean():.2f}, {100 * np.mean(c < .5):3.0f}% | {sa.mean():.2f} -> {sc.mean():.2f}, {100 * np.mean(sc >= .5):3.0f}%")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
