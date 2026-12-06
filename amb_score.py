"""Score every ambiguity detector with one protocol.

Items per split: all questions of the AmbiQT-style variants (label from the gold SQL) plus the
disambiguated rewrites (label: clear). A detector gives each item a score; the decision threshold
is chosen on the DEV split (best accuracy) and applied unchanged to the HELD-OUT split.

Reported on held-out: accuracy, precision, recall, F1, AUROC, and the share of disambiguated
rewrites wrongly flagged (wording sensitivity).

    python amb_score.py
"""
from __future__ import annotations

import json
import pickle
import re

import numpy as np

from pipeline import auroc
from vector_index import CACHE

SPLITS = ("dev", "heldout")


# ----------------------------------------------------------------------------- our detectors
def option_groups(W: np.ndarray, floor: float):
    """For every atom with look-alikes: (atom, [atom, alternatives...], strength)."""
    out = []
    for a in np.flatnonzero((W >= floor).any(1)):
        alts = np.flatnonzero(W[a] >= floor)
        out.append((a, np.concatenate([[a], alts]), float(W[a, alts].max())))
    return out


def ours_fixed(P, X, W, floor=0.9):
    """Original: the options of an atom split by the offline strength alone."""
    S = np.zeros(len(P))
    for a, grp, s in option_groups(W, floor):
        k = len(grp)
        p = np.array([1 - s + s / k] + [s / k] * (k - 1))
        h = -(p * np.log(p)).sum()
        S = np.maximum(S, np.sqrt(P[:, a]) * h)
    return S


def ours_wording(P, X, W, floor=0.5, temp=1.0, presence="max"):
    """Wording-aware: the options of an atom split by how strongly the cross-encoder, reading the
    question next to each column, supports each of them. A question that names one column
    explicitly gives that option most of the mass, so the entropy drops."""
    S = np.zeros(len(P))
    for a, grp, s in option_groups(W, floor):
        z = X[:, grp] / temp
        q = np.exp(z - z.max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        h = -(q * np.log(q + 1e-12)).sum(1)
        pres = P[:, grp].max(1) if presence == "max" else P[:, a]
        S = np.maximum(S, np.sqrt(pres) * h)
    return S


_WORD = re.compile(r"[a-z]+")


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and w[-3] in "sxz":
        return w[:-2]
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def name_tokens(col: str) -> set[str]:
    """Words of a column name: 'singer.performer_name' -> {'performer', 'name'}."""
    c = col.split(".")[-1]
    c = re.sub(r"([a-z])([A-Z])", r"\1 \2", c).lower()
    return {_stem(w) for w in _WORD.findall(c)}


def mention(q: str, cols: list[str]) -> np.ndarray:
    """1 for an option that the question names by a word no other option's name has.
    Names with separators are split into words; a name with no separator that was lower-cased
    from CamelCase ('operationyears') is matched by substring instead."""
    qw = {_stem(w) for w in _WORD.findall(q.lower())}
    raw = [c.split(".")[-1] for c in cols]
    toks = [name_tokens(c) for c in cols]
    glued = [len(t) == 1 and len(r) >= 10 for t, r in zip(toks, raw)]   # one long word: CamelCase lost
    out = np.zeros(len(cols))
    for i in range(len(cols)):
        if glued[i]:
            n = re.sub(r"[^a-z]", "", raw[i].lower())
            others = [re.sub(r"[^a-z]", "", raw[j].lower()) for j in range(len(cols)) if j != i]
            hit = any(len(w) >= 4 and w in n and not any(w in o for o in others) for w in qw)
            out[i] = 1.0 if hit else 0.0
        else:
            d = toks[i] - set().union(*(toks[:i] + toks[i + 1:]))
            out[i] = len(d & qw) / len(d) if d else 0.0
    return out


def ours_mention(P, X, W, atoms=None, q="", floor=0.9, beta=4.0, xenc=0.0, all_named=True):
    """Fixed-strength options, re-weighted by explicit mention of a column's own name words
    (and optionally by the cross-encoder). Naming one option resolves the ambiguity."""
    S = np.zeros(len(P))
    for a, grp, s in option_groups(W, floor):
        k = len(grp)
        prior = np.array([1 - s + s / k] + [s / k] * (k - 1))     # strength s: how open the choice is
        m = mention(q, [atoms[g][-1] for g in grp])
        if all_named and (m >= 0.5).all():
            continue                                               # every option named: the user wants them all
        z = beta * m + xenc * X[0, grp]
        p = prior * np.exp(z - z.max())                              # naming an option is evidence for it
        p /= p.sum()
        p = np.clip(p, 1e-12, 1)
        h = -(p * np.log(p)).sum()
        S = np.maximum(S, np.sqrt(P[:, grp].max(1)) * h)
    return S


def model_entropy(P, X, W):
    p = np.clip(P, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)).sum(1)


# ----------------------------------------------------------------------------- data
def load_split(split: str) -> list[dict]:
    """One row per item with the arrays our detectors need."""
    D = pickle.load(open(CACHE / f"amb_dump_{split}.pkl", "rb"))
    Dd = pickle.load(open(CACHE / f"amb_dump_disamb_{split}.pkl", "rb"))
    rows = []
    for v in D["variants"]:
        for i, (q, _) in enumerate(v["qs"]):
            if v["label"][i] is None:
                continue
            rows.append(dict(db=v["name"], q=q, label=bool(v["label"][i]), kind="original",
                             P=v["P"][i:i + 1], X=v["X"][i:i + 1], W=v["W"], atoms=v["atoms"]))
    W = {v["name"]: v["W"] for v in D["variants"]}
    A = {v["name"]: v["atoms"] for v in D["variants"]}
    for name, d in Dd.items():
        for i, q in enumerate(d["qs"]):
            rows.append(dict(db=name, q=q, label=False, kind="disambiguated",
                             P=d["P"][i:i + 1], X=d["X"][i:i + 1], W=W[name], atoms=A[name]))
    return rows


def score_ours(rows, fn, **kw):
    if fn is ours_mention:
        return np.array([float(fn(r["P"], r["X"], r["W"], atoms=r["atoms"], q=r["q"], **kw)[0]) for r in rows])
    return np.array([float(fn(r["P"], r["X"], r["W"], **kw)[0]) for r in rows])


def baseline_scores(rows, method, model, split):
    try:
        bl = {f"{r['db']}|{r['q']}": r["score"] for r in json.load(open(CACHE / f"bl_rows_{method}_{model}_{split}.json"))}
    except FileNotFoundError:
        return None
    s = [bl.get(f"{r['db']}|{r['q']}") for r in rows]
    if sum(x is None for x in s) > 0.02 * len(s):
        return None
    return np.array([0.0 if x is None else x for x in s])


# ----------------------------------------------------------------------------- metrics
def best_threshold(s, y):
    """Threshold with the best F1 on the given (dev) items."""
    cands = np.unique(s)
    if len(cands) <= 2 and set(cands) <= {0.0, 1.0}:
        return 0.5                                   # a binary decision is used as it is
    cands = np.concatenate([cands - 1e-9, [cands.max() + 1]])
    def f1(t):
        p = s > t
        tp = (p & y).sum()
        return 2 * tp / max(p.sum() + y.sum(), 1)
    return float(cands[int(np.argmax([f1(t) for t in cands]))])


TUNE_ON_ALL = True


def report(name, s_dev, y_dev, s_ho, y_ho, kind_ho, kind_dev):
    m = np.ones(len(s_dev), bool) if TUNE_ON_ALL else kind_dev == "original"
    t = best_threshold(s_dev[m], y_dev[m])
    p = s_ho > t
    orig = kind_ho == "original"
    yo, po = y_ho[orig], p[orig]
    tp = (po & yo).sum()
    prec = tp / max(po.sum(), 1)
    rec = tp / max(yo.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    fp_dis = p[kind_ho == "disambiguated"].mean()
    acc_all = (p == y_ho).mean()
    return dict(method=name, threshold=t, acc=(po == yo).mean(), prec=prec, rec=rec, f1=f1,
                auroc=auroc(s_ho[orig], yo), fp_disamb=fp_dis, acc_all=acc_all)


def main():
    data = {sp: load_split(sp) for sp in SPLITS}
    y = {sp: np.array([r["label"] for r in data[sp]]) for sp in SPLITS}
    kind = {sp: np.array([r["kind"] for r in data[sp]]) for sp in SPLITS}
    sel = json.load(open(CACHE / "amb_selected.json"))
    methods = {
        "ours (selected on dev)": lambda rows: score_ours(rows, ours_mention, floor=sel["floor"], beta=sel["beta"], xenc=sel["xenc"]),
        "ours without wording signal": lambda rows: score_ours(rows, ours_fixed, floor=0.9),
        "model entropy only": lambda rows: score_ours(rows, model_entropy),
    }
    out = []
    for name, fn in methods.items():
        out.append(report(name, fn(data["dev"]), y["dev"], fn(data["heldout"]), y["heldout"], kind["heldout"], kind["dev"]))
    for method, model in (("direct", "gpt-5.4"), ("verbal", "gpt-5.4"), ("interpret", "gpt-5.4"), ("sample", "gpt-5.4-mini"), ("intentrl", "IntentRL-4B"), ("xclf", "deberta")):
        sd, sh = baseline_scores(data["dev"], method, model, "dev"), baseline_scores(data["heldout"], method, model, "heldout")
        if sd is not None and sh is not None:
            out.append(report(f"LLM {method} ({model})", sd, y["dev"], sh, y["heldout"], kind["heldout"], kind["dev"]))
    n_o = (kind["heldout"] == "original").sum()
    print(f"held-out: {n_o} questions ({y['heldout'][kind['heldout'] == 'original'].sum()} ambiguous) "
          f"+ {(kind['heldout'] == 'disambiguated').sum()} disambiguated rewrites; thresholds chosen on dev")
    print(f"{'method':38s} {'acc':>6s} {'prec':>6s} {'rec':>6s} {'F1':>6s} {'AUROC':>6s} {'FP on rewrites':>15s}")
    for r in out:
        print(f"{r['method']:38s} {r['acc']:6.1%} {r['prec']:6.1%} {r['rec']:6.1%} {r['f1']:6.1%} {r['auroc']:6.3f} {r['fp_disamb']:15.1%}")
    json.dump(out, open(CACHE / "amb_score_results.json", "w"), indent=1)


if __name__ == "__main__":
    import sys
    TUNE_ON_ALL = len(sys.argv) < 2 or sys.argv[1] != "orig"
    main()


def select_on_dev():
    """Pick (floor, beta, xenc weight) and the threshold by dev F1; report held-out once."""
    data = {sp: load_split(sp) for sp in SPLITS}
    y = {sp: np.array([r["label"] for r in data[sp]]) for sp in SPLITS}
    kind = {sp: np.array([r["kind"] for r in data[sp]]) for sp in SPLITS}
    best = None
    for floor in (0.5, 0.7, 0.9):
        for beta in (0.0, 2.0, 4.0, 6.0, 8.0):
            for xw in (0.0, 0.5):
                s = score_ours(data["dev"], ours_mention, floor=floor, beta=beta, xenc=xw)
                t = best_threshold(s, y["dev"])
                p = s > t
                f1 = 2 * (p & y["dev"]).sum() / (p.sum() + y["dev"].sum())
                if best is None or f1 > best[0]:
                    best = (f1, floor, beta, xw)
                print(f"dev  floor {floor} beta {beta} xenc {xw}: F1 {f1:.3f}")
    f1, floor, beta, xw = best
    print(f"\nselected on dev: floor {floor}, beta {beta}, xenc {xw} (dev F1 {f1:.3f})")
    sd = score_ours(data["dev"], ours_mention, floor=floor, beta=beta, xenc=xw)
    sh = score_ours(data["heldout"], ours_mention, floor=floor, beta=beta, xenc=xw)
    r = report("ours (selected on dev)", sd, y["dev"], sh, y["heldout"], kind["heldout"], kind["dev"])
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    json.dump(dict(floor=floor, beta=beta, xenc=xw, threshold=r["threshold"], heldout=r),
              open(CACHE / "amb_selected.json", "w"), indent=1)


def other_rows(split: str) -> list[dict]:
    D = pickle.load(open(CACHE / f"amb_dump_{split}.pkl", "rb"))
    rows = []
    for v in D["variants" if split == "tables" else "dbs"]:
        for i, (q, _) in enumerate(v["qs"]):
            if v["label"][i] is None:
                continue
            kind = v["kind"] if split == "tables" else v["config"][i]
            rows.append(dict(db=v["name"], q=q, label=bool(v["label"][i]), kind=kind,
                             P=v["P"][i:i + 1], X=v["X"][i:i + 1], W=v["W"], atoms=v["atoms"]))
    return rows


def eval_other(split: str) -> list[dict]:
    """Transfer: every threshold and hyperparameter comes from AmbiQT column-synonym dev."""
    sel = json.load(open(CACHE / "amb_selected.json"))
    dev = load_split("dev")
    y_dev = np.array([r["label"] for r in dev])
    rows = other_rows(split)
    y = np.array([r["label"] for r in rows])
    kinds = np.array([r["kind"] for r in rows])
    methods = {
        "ours": (score_ours(dev, ours_mention, floor=sel["floor"], beta=sel["beta"], xenc=sel["xenc"]),
                 score_ours(rows, ours_mention, floor=sel["floor"], beta=sel["beta"], xenc=sel["xenc"])),
        "ours without wording signal": (score_ours(dev, ours_fixed, floor=0.9), score_ours(rows, ours_fixed, floor=0.9)),
        "model entropy only": (score_ours(dev, model_entropy), score_ours(rows, model_entropy)),
    }
    for method, model in (("direct", "gpt-5.4"), ("interpret", "gpt-5.4"), ("sample", "gpt-5.4-mini"), ("intentrl", "IntentRL-4B")):
        sd, so = baseline_scores(dev, method, model, "dev"), baseline_scores(rows, method, model, split)
        if sd is not None and so is not None:
            methods[f"LLM {method} ({model})"] = (sd, so)
    out = []
    print(f"\n{split}: {len(rows)} questions, {y.sum()} ambiguous; thresholds from AmbiQT dev")
    groups = [("all", np.ones(len(rows), bool))] + [(k, kinds == k) for k in sorted(set(kinds))]
    print(f"{'method':32s}" + "".join(f"{g:>26s}" for g, _ in groups))
    for name, (sd, so) in methods.items():
        t = best_threshold(sd, y_dev)
        p = so > t
        cells, res = [], {"method": name}
        for g, m in groups:
            tp = (p[m] & y[m]).sum()
            f1 = 2 * tp / max(p[m].sum() + y[m].sum(), 1)
            acc = (p[m] == y[m]).mean()
            res[g] = dict(acc=float(acc), f1=float(f1), auroc=auroc(so[m], y[m]), n=int(m.sum()), amb=int(y[m].sum()))
            cells.append(f"acc {acc:5.1%} F1 {f1:5.1%} AUC {res[g]['auroc']:.2f}")
        print(f"{name:32s}" + "".join(f"{c:>26s}" for c in cells))
        out.append(res)
    json.dump(out, open(CACHE / f"amb_score_{split}.json", "w"), indent=1)
    return out


# ----------------------------------------------------------------------------- vague concepts
_CONCEPTS: dict = {}


def concept_parts(rows) -> list[dict]:
    """Per row: (presence, options entropy) for every concept of its database."""
    from base_intents import load_database
    from concepts import concepts
    from structure import embed_tagged
    names = sorted({r["db"] for r in rows})
    cs_all = {n: concepts(load_database(n)) for n in names}
    texts, keys = [], []
    for n in names:
        for i, c in enumerate(cs_all[n]):
            for t in [c["phrase"]] + c["examples"]:
                texts.append(t); keys.append((n, i))
    tag = f"concepts_{len(names)}_{names[0][:20]}"
    E_all = embed_tagged(tag, texts)
    Q = embed_tagged(f"questions_{tag}", [r["q"] for r in rows])
    for n in names:
        idx = [k for k, key in enumerate(keys) if key[0] == n]
        _CONCEPTS[n] = (cs_all[n], E_all[idx] if idx else np.zeros((0, E_all.shape[1]), np.float32),
                        np.array([keys[k][1] for k in idx], dtype=int))
    out = []
    for r, q in zip(rows, Q):
        cs, E, owner = _CONCEPTS[r["db"]]
        parts = []
        if len(cs):
            sims = E @ q
            for i, c in enumerate(cs):
                sim = float(sims[owner == i].max())
                # best-role cross-encoder logit of each candidate column
                logits = []
                for col in c["columns"]:
                    js = [j for j, a in enumerate(r["atoms"]) if a[-1] == col and a[0] in
                          ("select", "filter", "group", "order", "extreme", "agg")]
                    logits.append(float(r["X"][0, js].max()) if js else -20.0)
                parts.append((sim, np.array(logits), c["columns"]))
        out.append(parts)
    return out


def concept_score(rows, parts, temp=2.0, beta=4.0, sim0=0.5, min_logit=-2.0):
    S = np.zeros(len(rows))
    for k, (r, ps) in enumerate(zip(rows, parts)):
        best = 0.0
        for sim, logits, cols in ps:
            keep = logits > min_logit                    # candidates the question could plausibly mean
            if keep.sum() < 2 or sim < sim0:
                continue
            m = mention(r["q"], [cols[i] for i in np.flatnonzero(keep)])
            if (m >= 0.5).all():
                continue
            z = logits[keep] / temp + beta * m
            p = np.exp(z - z.max()); p /= p.sum()
            h = float(-(p * np.log(p + 1e-12)).sum())
            best = max(best, h * (sim - sim0) / (1 - sim0))
        S[k] = best
    return S


def cv_ambrosia(folds=2, seed=0):
    """2-fold cross-validation by database on AMBROSIA: settings + threshold chosen on one fold."""
    import itertools, random as _r
    rows = other_rows("ambrosia")
    y = np.array([r["label"] for r in rows])
    parts = concept_parts(rows)
    sel = json.load(open(CACHE / "amb_selected.json"))
    look = score_ours(rows, ours_mention, floor=sel["floor"], beta=sel["beta"])
    dbs = sorted({r["db"] for r in rows}); _r.Random(seed).shuffle(dbs)
    fold = {d: i % folds for i, d in enumerate(dbs)}
    f = np.array([fold[r["db"]] for r in rows])
    grid = list(itertools.product((1.0, 2.0, 4.0), (0.0, 4.0), (0.3, 0.4, 0.5), (-4.0, -2.0, 0.0)))
    cache = {g: np.maximum(look, concept_score(rows, parts, temp=g[0], beta=g[1], sim0=g[2], min_logit=g[3])) for g in grid}
    pred = np.zeros(len(rows), bool); score = np.zeros(len(rows))
    for k in range(folds):
        tr, te = f != k, f == k
        best = None
        for g, s in cache.items():
            t = best_threshold(s[tr], y[tr]); p = s[tr] > t
            f1 = 2 * (p & y[tr]).sum() / (p.sum() + y[tr].sum())
            if best is None or f1 > best[0]:
                best = (f1, g, t)
        _, g, t = best
        pred[te] = cache[g][te] > t
        score[te] = cache[g][te]
        print(f"fold {k}: chose temp {g[0]} beta {g[1]} sim0 {g[2]} min_logit {g[3]} threshold {t:.3f}")
    kinds = np.array([r["kind"] for r in rows])
    for name, m in (("all", np.ones(len(rows), bool)), ("2cols", kinds == "2cols"), ("2tabs", kinds == "2tabs")):
        tp = (pred[m] & y[m]).sum()
        print(f"{name:6s} acc {(pred[m] == y[m]).mean():.1%}  prec {tp / max(pred[m].sum(), 1):.1%}  rec {tp / y[m].sum():.1%}  "
              f"F1 {2 * tp / (pred[m].sum() + y[m].sum()):.1%}  AUROC {auroc(score[m], y[m]):.3f}")
    json.dump(dict(pred=pred.tolist(), score=score.tolist()), open(CACHE / "amb_cv_ambrosia.json", "w"))


def concept_score2(rows, parts, temp=2.0, beta=4.0, delta=3.0, use_sim=False, sim0=0.3):
    """A concept is relevant when the question is predicted to use one of its columns (P);
    its options are the columns the cross-encoder scores within `delta` of the best one."""
    S = np.zeros(len(rows))
    for k, (r, ps) in enumerate(zip(rows, parts)):
        best = 0.0
        for sim, logits, cols in ps:
            if use_sim and sim < sim0:
                continue
            pres = 0.0
            for col in cols:
                js = [j for j, a in enumerate(r["atoms"]) if a[-1] == col]
                if js:
                    pres = max(pres, float(r["P"][0, js].max()))
            keep = logits >= logits.max() - delta
            if keep.sum() < 2:
                continue
            m = mention(r["q"], [cols[i] for i in np.flatnonzero(keep)])
            if (m >= 0.5).all():
                continue
            z = logits[keep] / temp + beta * m
            p = np.exp(z - z.max()); p /= p.sum()
            h = float(-(p * np.log(p + 1e-12)).sum())
            best = max(best, np.sqrt(pres) * h)
        S[k] = best
    return S


def cv_ambrosia2(folds=2, seed=0):
    import itertools, random as _r
    rows = other_rows("ambrosia")
    y = np.array([r["label"] for r in rows])
    parts = concept_parts(rows)
    sel = json.load(open(CACHE / "amb_selected.json"))
    look = score_ours(rows, ours_mention, floor=sel["floor"], beta=sel["beta"])
    dbs = sorted({r["db"] for r in rows}); _r.Random(seed).shuffle(dbs)
    fold = {d: i % folds for i, d in enumerate(dbs)}
    f = np.array([fold[r["db"]] for r in rows])
    grid = list(itertools.product((1.0, 2.0), (0.0, 4.0), (1.0, 2.0, 3.0, 5.0), (False, True)))
    cache = {}
    for g in grid:
        c = concept_score2(rows, parts, temp=g[0], beta=g[1], delta=g[2], use_sim=g[3])
        cache[g] = np.maximum(look, c)
        print(f"  temp {g[0]} beta {g[1]} delta {g[2]} sim {g[3]}: AUROC (all data, diagnostic) {auroc(c, y):.3f}", flush=True)
    pred = np.zeros(len(rows), bool); score = np.zeros(len(rows))
    for k in range(folds):
        tr, te = f != k, f == k
        best = None
        for g, s in cache.items():
            t = best_threshold(s[tr], y[tr]); p = s[tr] > t
            f1 = 2 * (p & y[tr]).sum() / (p.sum() + y[tr].sum())
            if best is None or f1 > best[0]:
                best = (f1, g, t)
        _, g, t = best
        pred[te] = cache[g][te] > t; score[te] = cache[g][te]
        print(f"fold {k}: chose temp {g[0]} beta {g[1]} delta {g[2]} sim {g[3]} threshold {t:.3f}")
    kinds = np.array([r["kind"] for r in rows])
    res = {}
    for name, m in (("all", np.ones(len(rows), bool)), ("2cols", kinds == "2cols"), ("2tabs", kinds == "2tabs")):
        tp = (pred[m] & y[m]).sum()
        res[name] = dict(acc=float((pred[m] == y[m]).mean()), prec=float(tp / max(pred[m].sum(), 1)), rec=float(tp / y[m].sum()),
                         f1=float(2 * tp / (pred[m].sum() + y[m].sum())), auroc=auroc(score[m], y[m]))
        print(f"{name:6s} " + "  ".join(f"{k} {v:.3f}" for k, v in res[name].items()))
    json.dump(dict(pred=pred.tolist(), score=score.tolist(), res=res), open(CACHE / "amb_cv_ambrosia2.json", "w"))
