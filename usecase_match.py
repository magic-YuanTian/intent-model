"""Ambiguity of "one word, several columns or tables" by matching the question to offline use cases (usecase.py). No LLM online.

Every column and table has a few use cases: a question a user would ask (u) and the words in it that stand for the
element (w).  Three ways to decide, thresholds chosen on the few-shot databases and applied to the test databases:
    question   the whole question against the use-case questions: the two best elements are almost equally close
    phrase     some phrase of the question is close to the phrases of two elements, almost equally
    phrase+    the same, and no other phrase of the question prefers one of the two

    python usecase_match.py <bge|aw>
"""
import itertools, json, pickle, re, sys
import numpy as np

import emb_match as M
from vector_index import CACHE

U = json.load(open(CACHE / "usecase1.json"))
DBS = json.load(open(CACHE / "usecase1_dbs.json"))
DEV, TEST = [d for d in DBS[:10] if d in U], [d for d in DBS[10:] if d in U]


def grams(q):
    w = re.findall(r"[a-z0-9]+", q.lower()); out = []
    for n in (1, 2, 3):
        for i in range(len(w) - n + 1):
            g = w[i:i + n]
            if g[0] not in M.STOP and g[-1] not in M.STOP and (n > 1 or len(g[0]) > 2):
                out.append((" ".join(g), set(range(i, i + n))))
    return out


class DB:
    def __init__(self, E, name):
        self.el = sorted(U[name]); x = U[name]
        self.kind = np.array(["." in e for e in self.el])
        ut = [(i, t.lower()) for i, e in enumerate(self.el) for t in x[e]["u"]]
        wt = [(i, t.lower()) for i, e in enumerate(self.el) for t in dict.fromkeys(x[e]["w"] + [M.words(e.split(".")[-1])])]
        self.uo, self.uv = np.array([i for i, _ in ut]), E([t for _, t in ut])
        self.wo, self.wv = np.array([i for i, _ in wt]), E([t for _, t in wt])

    def per_el(self, S, own):
        return M.to_el(S, own, len(self.el))


def feats(E, D, q):
    """question: (best, second, i, j) over elements of the same kind; phrase: the same for the phrase whose second element is closest."""
    s = D.per_el(E([q.lower()]) @ D.uv.T, D.uo)[0]
    o = np.argsort(-s); i = o[0]; j = next(k for k in o[1:] if D.kind[k] == D.kind[i])
    G = grams(q) or [(q.lower(), set())]
    S = D.per_el(E([g for g, _ in G]) @ D.wv.T, D.wo)                    # phrase x element
    best = None
    for k, (g, pos) in enumerate(G):
        o2 = np.argsort(-S[k]); a = o2[0]; b = next((x for x in o2[1:] if D.kind[x] == D.kind[a]), None)
        if b is None: continue
        if best is None or S[k, b] > best[1]:
            other = [m for m, (_, p2) in enumerate(G) if not (p2 & pos)]
            pref = float(np.abs(S[other, a] - S[other, b]).max()) if other else 0.0   # another phrase prefers a or b
            best = (float(S[k, a]), float(S[k, b]), int(a), int(b), g, pref)
    return dict(q1=float(s[i]), q2=float(s[j]), qi=int(i), qj=int(j), p1=best[0], p2=best[1], pi=best[2], pj=best[3], span=best[4], pref=best[5])


def rows(E):
    import ambrosia as A, baseline_llm2 as B, detector as Dt
    gold = {}
    for r in A.test_rows(types=("vague",), split="test"):
        qs = [x for x in r["gold_queries"].split("\n\n") if x.strip()]
        if r["label"] and len(qs) >= 2:
            a, b = M.IDS(qs[0]) - M.KW, M.IDS(qs[1]) - M.KW
            gold[(r["db"], r["question"])] = (a - b, b - a)
    ours = {}
    for s in ("ambrosia-dev", "ambrosia-test"):
        for f in pickle.load(open(CACHE / f"detfeats_AW10_{s}.pkl", "rb")):
            ours[(f["db"], f["q"])] = (Dt.score(f), f.get("label"))
    dev = [(d, q, bool(l)) for (d, q), (_, l) in ours.items() if d in DEV]
    test = [(d, q, bool(l)) for _, d, q, l in B.items("ambv") if d in TEST]
    cache, out = {}, {}
    for name, items in (("dev", dev), ("test", test)):
        R = []
        for d, q, l in items:
            D = cache.get(d) or cache.setdefault(d, DB(E, d))
            f = feats(E, D, q); f.update(db=d, q=q, y=l, ours=ours.get((d, q), (np.nan,))[0])
            g = gold.get((d, q))
            if g:
                last = lambda i: D.el[i].split(".")[-1]
                hit = lambda i, j: (last(i) in g[0] and last(j) in g[1]) or (last(i) in g[1] and last(j) in g[0])
                f.update(gq=hit(f["qi"], f["qj"]), gp=hit(f["pi"], f["pj"]), names=(D.el[f["pi"]], D.el[f["pj"]]))
            R.append(f)
        out[name] = R
    return out


RULES = {
    "question": (lambda f, t: f["q1"] - f["q2"] <= t[0], [np.arange(0.0, 0.31, 0.01)]),
    "phrase": (lambda f, t: f["p2"] >= t[0] and f["p1"] - f["p2"] <= t[1], [np.arange(0.4, 0.96, 0.05), np.arange(0.0, 0.31, 0.02)]),
    "phrase+": (lambda f, t: f["p2"] >= t[0] and f["p1"] - f["p2"] <= t[1] and f["pref"] <= t[2],
                [np.arange(0.4, 0.96, 0.05), np.arange(0.0, 0.31, 0.02), np.arange(0.05, 0.61, 0.05)]),
}


def f1(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool); tp = (y & p).sum()
    return 200 * tp / max(2 * tp + (p & ~y).sum() + (y & ~p).sum(), 1)


def main(model="bge"):
    E = M.Emb("t10" if model == "aw" else model)
    if model == "aw":
        import torch, joint as J
        net = J.Net(); net.load_state_dict(torch.load(CACHE / "joint_AW10.pt", map_location="cpu")); E.enc = net.enc.eval()
    R = rows(E); yd, yt = [f["y"] for f in R["dev"]], [f["y"] for f in R["test"]]
    print(f"[{model}] few-shot databases {len(DEV)}: {len(yd)} questions ({sum(yd)} ambiguous) | test databases {len(TEST)}: {len(yt)} questions ({sum(yt)} ambiguous)")
    amb = [f for f in R["test"] if "gq" in f]
    print(f"   the two best elements are the two columns/tables of the reference SQL: whole question {100 * np.mean([f['gq'] for f in amb]):.0f}%, "
          f"best phrase {100 * np.mean([f['gp'] for f in amb]):.0f}%  ({len(amb)} ambiguous test questions)")
    for n, (rule, grid) in RULES.items():
        best = max(itertools.product(*grid), key=lambda t: f1(yd, [rule(f, t) for f in R["dev"]]))
        print(f"   {n:9s} thresholds {tuple(round(float(x), 2) for x in best)}  few-shot F1 {f1(yd, [rule(f, best) for f in R['dev']]):5.1f}"
              f"   test {M.prf(yt, [rule(f, best) for f in R['test']])}")
        if n == "phrase+":
            pred = [rule(f, best) for f in R["test"]]
    o = np.array([f["ours"] for f in R["test"]]); ok = ~np.isnan(o)
    print(f"   our detector AW10 at 0.5 (test, {ok.sum()} with a stored score): {M.prf(np.array(yt)[ok], o[ok] >= .5)}")
    print(f"   AUROC on test: question gap {M.auroc(yt, [-(f['q1'] - f['q2']) for f in R['test']]):.3f}, phrase gap {M.auroc(yt, [-(f['p1'] - f['p2']) for f in R['test']]):.3f}, "
          f"phrase second {M.auroc(yt, [f['p2'] for f in R['test']]):.3f}, other phrase prefers {M.auroc(yt, [-f['pref'] for f in R['test']]):.3f}")
    for f, p in list(zip(R["test"], pred))[:400:9]:
        D = None
        print(f"      {'AMB ' if f['y'] else 'clear'} -> {'AMB ' if p else 'clear'} | {f['q'][:78]!r} | phrase {f['span']!r} {f['p1']:.2f}/{f['p2']:.2f} other {f['pref']:.2f} | q gap {f['q1'] - f['q2']:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
