"""Can embedding matching alone tell that one word of a question fits several columns?  No LLM, no training.

Three measurements on the AMBROSIA questions where one word fits several columns or tables ("vague"):

  pairs     offline: are the two columns (tables) that the gold readings differ in closer to each other than
            other pairs of the same database?                       rank of the gold pair, AUROC over all pairs
  detect    online: a span of the question matches two schema elements about equally.  Features of the best
            span (similarity to the best and second-best element, their gap); a logistic regression fitted on the
            AMBROSIA few-shot databases, measured on the test databases
  strength  the cosine of a word group's members replaces (or is added to) the offline LLM strength in the
            fixed rule; threshold chosen on the two dev sets

    python emb_match.py <model>      # deberta (public base, mean pooled) | t10 (our encoder, mean pooled)
                                     # | bge (BAAI/bge-large-en-v1.5; a diagnostic, not part of the system)
"""
import collections, itertools, json, os, pickle, re, sys
import numpy as np
import torch
from vector_index import CACHE

NAMES = {"deberta": "microsoft/deberta-v3-base", "t10": "microsoft/deberta-v3-base", "bge": "BAAI/bge-large-en-v1.5"}
STOP = set("a an the of in on at for to from by with and or is are was were be been do does did what which who whom whose "
           "how many much show list give me tell all each every that this these those there their its it as than have has "
           "had please find get display return i we you can could would should s any some".split())
words = lambda s: re.sub(r"([a-z])([A-Z])", r"\1 \2", s).replace("_", " ").lower().strip()


class Emb:
    def __init__(self, model):
        from transformers import AutoModel, AutoTokenizer
        self.model, self.store = model, {}
        self.tok = AutoTokenizer.from_pretrained(NAMES[model])
        if model == "t10":
            import joint as J
            net = J.Net(); net.load_state_dict(torch.load(CACHE / "joint_T10.pt", map_location="cpu")); self.enc = net.enc.eval()
        else:
            self.enc = AutoModel.from_pretrained(NAMES[model]).eval()

    @torch.no_grad()
    def __call__(self, texts):
        new = sorted({t for t in texts if t not in self.store}, key=len)
        for i in range(0, len(new), 128):
            b = new[i:i + 128]
            enc = self.tok(b, truncation=True, max_length=48, padding=True, return_tensors="pt")
            h = self.enc(**enc).last_hidden_state
            if self.model == "bge":
                v = h[:, 0]
            else:
                m = enc["attention_mask"][:, :, None].float(); v = (h * m).sum(1) / m.sum(1)
            v = torch.nn.functional.normalize(v, dim=-1).numpy()
            self.store.update(zip(b, v))
        return np.stack([self.store[t] for t in texts])


def auroc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
    for v in np.unique(s):                                   # average ranks of ties
        m = s == v
        if m.sum() > 1: r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def prf(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool); tp = (y & p).sum()
    P, R = tp / max(p.sum(), 1), tp / max(y.sum(), 1)
    return f"F1 {200 * P * R / max(P + R, 1e-9):5.1f} (P {100 * P:3.0f} R {100 * R:3.0f})"


DESC = os.environ.get("DESC", "")                         # "" names only | d name + LLM sentence | w name + LLM phrases | dw both
SUBSET = DESC or os.environ.get("SUBSET", "")             # only the databases that have descriptions (emb_desc.py)
_D = json.load(open(CACHE / "col_desc1.json")) if SUBSET else {}
_DB = {}
def elements(name):
    """[(element, kind, texts)]: every column and table of a database; an element is matched by its best text."""
    if name not in _DB:
        from base_intents import load_database
        db = load_database(name); out = []
        for e, kind in [(c, "col") for c in sorted(db.columns)] + [(t, "tab") for t in db.tables]:
            n = words(e.split(".")[-1]); x = _D.get(name, {}).get(e, {}); ts = [n]
            if "d" in DESC and x.get("d"): ts.append(x["d"].lower())
            if "w" in DESC: ts += [w.lower() for w in x.get("w", [])]
            out.append((e, kind, list(dict.fromkeys(ts))))
        _DB[name] = out
    return _DB[name]


def el_vecs(E, name):
    el = elements(name)
    return E([t for _, _, ts in el for t in ts]), np.array([i for i, (_, _, ts) in enumerate(el) for _ in ts])


def to_el(S, own, n):
    """Similarity to texts [.., texts] -> to elements [.., n]: an element's best text."""
    out = np.full(S.shape[:-1] + (n,), -1.0)
    for i in range(n):
        out[..., i] = S[..., own == i].max(-1)
    return out


IDS = lambda sql: set(re.findall(r"[a-z_][a-z0-9_]*", sql.lower()))
KW = IDS("select from where join on as and or group by order having limit distinct count sum avg min max inner left desc asc in not null is like between union t1 t2 t3 t4")


def pairs(E):
    import ambrosia as A
    ranks, ys, ss, n_none = [], [], [], 0
    for r in A.test_rows(types=("vague",), split="test"):
        qs = [q for q in r["gold_queries"].split("\n\n") if q.strip()]
        if not r["label"] or len(qs) < 2 or (SUBSET and r["db"] not in _D):
            continue
        a, b = IDS(qs[0]) - KW, IDS(qs[1]) - KW; da, db_ = a - b, b - a
        el = elements(r["db"]); V, own = el_vecs(E, r["db"])
        M = to_el(to_el(V @ V.T, own, len(el)).T, own, len(el))          # element x element: best pair of texts
        cand = [(i, j) for i, j in itertools.combinations(range(len(el)), 2) if el[i][1] == el[j][1] and el[i][2][0] != el[j][2][0]]   # same name = a key copy
        last = lambda i: el[i][0].split(".")[-1]
        gold = [(last(i) in da and last(j) in db_) or (last(i) in db_ and last(j) in da) for i, j in cand]
        if not any(gold):
            n_none += 1; continue
        s = np.array([float(M[i, j]) for i, j in cand])
        ranks.append(int((s > s[np.array(gold)].max()).sum()) + 1); ys += gold; ss += s.tolist()
        if len(ranks) % 60 == 1:
            o = np.argsort(-s)[:3]; g = int(np.argmax(np.where(gold, s, -9)))
            print(f"   e.g. {r['question'][:70]!r}: gold {el[cand[g][0]][0]} ~ {el[cand[g][1]][0]} {s[g]:.2f} (rank {ranks[-1]} of {len(cand)}); top: " + "; ".join(f"{el[cand[k][0]][0]} ~ {el[cand[k][1]][0]} {s[k]:.2f}" for k in o))
    ranks = np.array(ranks)
    print(f"[pairs] {len(ranks)} ambiguous questions with a gold pair ({n_none} without); candidates per question: all pairs of columns / of tables")
    print(f"   gold pair is rank 1: {100 * (ranks == 1).mean():.0f}%   in top 3: {100 * (ranks <= 3).mean():.0f}%   median rank {np.median(ranks):.0f}"
          f"   AUROC gold pair vs other pairs {auroc(ys, ss):.3f}   (pairs {len(ys)}, gold {sum(ys)})")


def spans(q):
    w = [x for x in re.findall(r"[a-z0-9]+", q.lower())]
    out = [x for x in w if x not in STOP and len(x) > 2]
    out += [f"{a} {b}" for a, b in zip(w, w[1:]) if a not in STOP and b not in STOP]
    return list(dict.fromkeys(out)) or [q.lower()]


FEATS = ("sim best", "sim second", "gap", "question: sim second", "question: gap", "a or b named elsewhere", "a and b named elsewhere", "largest gap a-b over spans")


def qfeat(E, db, q):
    """Best span = the one whose second-best element is most similar; a, b = its two best elements.  Then: how well any
    span matches a or b (a clear question names one of them), and the largest difference between a and b over the spans."""
    el = elements(db); (V, own), sp = el_vecs(E, db), spans(q)
    S = to_el(E(sp) @ V.T, own, len(el)); top = np.sort(S, 1)[:, ::-1][:, :2]
    k = int(top[:, 1].argmax()); w = np.sort(to_el(E([q.lower()]) @ V.T, own, len(el)), 1)[0, ::-1]
    ia, ib = np.argsort(-S[k])[:2]; na, nb = S[:, ia].max(), S[:, ib].max()
    return [top[k, 0], top[k, 1], top[k, 0] - top[k, 1], w[1], w[0] - w[1], max(na, nb), min(na, nb), float(np.abs(S[:, ia] - S[:, ib]).max())]


def detect(E):
    class LogisticRegression:                              # plain logistic regression on standardised features (no sklearn here)
        def __init__(self, **k): pass
        def fit(self, X, y):
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
            A = torch.tensor(np.c_[(X - self.mu) / self.sd, np.ones(len(X))], dtype=torch.float64); t = torch.tensor(y, dtype=torch.float64)
            w = torch.zeros(A.shape[1], dtype=torch.float64, requires_grad=True); opt = torch.optim.LBFGS([w], max_iter=500)
            def closure():
                opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(A @ w, t) + 0.001 * (w[:-1] ** 2).sum(); l.backward(); return l
            opt.step(closure); self.w = w.detach().numpy(); return self
        def predict_proba(self, X):
            p = 1 / (1 + np.exp(-(np.c_[(X - self.mu) / self.sd, np.ones(len(X))] @ self.w))); return np.c_[1 - p, p]
    import detector as D
    F = {s: [f for f in pickle.load(open(CACHE / f"detfeats_T10_{s}.pkl", "rb")) if not SUBSET or f["db"] in _D] for s in ("ambrosia-dev", "ambrosia-test")}
    X = {s: np.array([qfeat(E, f["db"], f["q"]) for f in F[s]]) for s in F}
    Y = {s: np.array([f["label"] for f in F[s]]) for s in F}
    O = {s: np.array([D.score(f) for f in F[s]]) for s in F}
    yt = Y["ambrosia-test"]
    print(f"[detect] fitted on {len(Y['ambrosia-dev'])} few-shot questions, measured on {len(yt)} test questions ({yt.sum()} ambiguous)")
    for i, n in enumerate(FEATS):
        print(f"   AUROC of {n:28s} {auroc(yt, X['ambrosia-test'][:, i]):.3f}")
    print(f"   AUROC of our score            {auroc(yt, O['ambrosia-test']):.3f}   at 0.5: {prf(yt, O['ambrosia-test'] >= .5)}")
    for name, cols in (("embedding features only", lambda s: X[s]), ("embedding features + our score", lambda s: np.c_[X[s], O[s]])):
        m = LogisticRegression(C=10, max_iter=2000).fit(cols("ambrosia-dev"), Y["ambrosia-dev"])
        p = m.predict_proba(cols("ambrosia-test"))[:, 1]
        print(f"   {name:32s} AUROC {auroc(yt, p):.3f}   at 0.5: {prf(yt, p >= .5)}")


def strength(E):
    import curve as C, triggers as TR
    sets = ("ambrosia-dev", "ambiqt-dev", "ambrosia-test", "ambiqt-heldout", "ambiqt-tables")
    F = {s: pickle.load(open(CACHE / f"detfeats_T10_{s}.pkl", "rb")) for s in sets}
    def cos(g):
        V = E([words(m.split(".")[-1]) for m in g["members"]])
        return min(float(V[i] @ V[j]) for i, j in itertools.combinations(range(len(V)), 2)) if len(V) > 1 else 0.0
    G = {s: [[(d["open"], d["strength"], cos(g)) for g, d in zip(f["groups"], C.all_groups(f))] for f in F[s]] for s in sets}
    R = {s: [max([t["open"] for t in TR.current(f)], default=0.0) for f in F[s]] for s in sets}
    Y = {s: np.array([f["label"] for f in F[s]]) for s in sets}
    al = [(o, st, c) for s in ("ambrosia-dev", "ambiqt-dev") for gs in G[s] for o, st, c in gs]
    print(f"[strength] dev groups {len(al)}: correlation of member cosine with the offline strength {np.corrcoef([x[1] for x in al], [x[2] for x in al])[0, 1]:.2f}")
    def pred(s, mode, t):
        out = []
        for gs, r in zip(G[s], R[s]):
            ok = {"llm": lambda st, c: st >= .5, "cos": lambda st, c: c >= t, "either": lambda st, c: st >= .5 or c >= t,
                  "both": lambda st, c: st >= .5 and c >= t, "none": lambda st, c: True}[mode]
            out.append(r >= .5 or any(o >= .5 and ok(st, c) for o, st, c in gs))
        return np.array(out)
    f1 = lambda y, p: 2 * (y & p).sum() / max(y.sum() + p.sum(), 1)
    grid = np.quantile([x[2] for x in al], np.linspace(0.02, 0.98, 49))
    for mode in ("llm", "none", "cos", "either", "both"):
        t = 0.0 if mode in ("llm", "none") else max(grid, key=lambda t: np.mean([f1(Y[s], pred(s, mode, t)) for s in ("ambrosia-dev", "ambiqt-dev")]))
        print(f"   gate {mode:7s} (cosine >= {t:.3f})  " + "  ".join(f"{s} {prf(Y[s], pred(s, mode, t))}" for s in sets))


if __name__ == "__main__":
    E = Emb(sys.argv[1])
    for step in (sys.argv[2:] or ["pairs", "detect", "strength"]):
        {"pairs": pairs, "detect": detect, "strength": strength}[step](E)
