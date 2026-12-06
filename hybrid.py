"""Score base-intent atoms for a question, combining the two indexes.

    desc   : cosine(question, LLM description of the atom)                      (vector_index.py)
    cat    : max cosine over catalogue questions whose SQL contains the atom     (pipeline.py)
    knn    : posterior over the k nearest catalogue questions, marginalised to atoms

All methods return a score matrix [n_questions, n_atoms]; the same metrics are applied to each.

    python hybrid.py concert_singer pets_1 car_1 world_1 flight_2
"""
from __future__ import annotations

import collections
import json
import re
import sqlite3
import sys

import numpy as np

from base_intents import SPIDER, enumerate_base_intents, load_database
from canon import canonical, canonical_space, column_classes
from coverage import decompose
from pipeline import auroc, build
from structure import embed_tagged
from vector_index import describe_atoms, embed

KINDS = ("select", "filter", "group", "order", "agg", "extreme", "count", "table", "join")


_IN_SUB = re.compile(r"\bin\s*\(\s*select", re.I)
_SPIDER: dict = {}


def _spider(f: str) -> list[dict]:
    if f not in _SPIDER:
        _SPIDER[f] = json.load(open(SPIDER / f))
    return _SPIDER[f]


STOP = set("a an the of in on at to by is are was were be as or and no not do does did me my we us it its "
           "for from with all any each per than that this what which who how many much most least".split())


def value_hits(db, questions: list[str], cls=None) -> list[dict[str, float]]:
    """Columns one of whose stored text values literally appears in the question (word n-grams).
    Values shorter than 4 characters must match with their exact case; stop words never match."""
    index = collections.defaultdict(set)
    con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "ignore")
    for k, c in db.columns.items():
        if c.data_numeric:
            continue
        try:
            vals = [r[0] for r in con.execute(f'SELECT DISTINCT "{c.name}" FROM "{c.table}" LIMIT 5000')]
        except sqlite3.Error:
            continue
        for v in vals:
            v = str(v).strip()
            if len(v) > 1 and v.lower() not in STOP:
                index[v if len(v) < 4 else v.lower()].add(cls.get(k, k) if cls else k)
    out = []
    for q in questions:
        toks = re.findall(r"[A-Za-z0-9]+(?:[.'&-][A-Za-z0-9]+)*", q)
        hit: dict[str, float] = {}
        for n in range(1, 7):
            for i in range(len(toks) - n + 1):
                span = " ".join(toks[i:i + n])
                cols = index.get(span if len(span) < 4 else span.lower(), ())
                for c in cols:                    # a value stored in k columns is 1/k evidence for each
                    hit[c] = max(hit.get(c, 0.0), 1.0 / len(cols))
        out.append(hit)
    return out


def load(name: str, catalogue=build, canon: bool = False, questions=None):
    """Everything needed to score one database."""
    db = load_database(name)
    raw = [a for a in enumerate_base_intents(db) if a[0] != "value"]
    cls = column_classes(db) if canon else None
    conv = (lambda at, ops: canonical(at, ops, cls)) if canon else (lambda at, ops: {tuple(a) for a in at})
    atoms = canonical_space(raw, cls) if canon else raw
    pos = {a: i for i, a in enumerate(atoms)}
    cat = catalogue(name)
    C = embed_tagged(f"cat_{getattr(catalogue, 'tag', 'x')}_{name}", [c["question"] for c in cat]) \
        if hasattr(catalogue, "tag") else embed([c["question"] for c in cat])
    M = np.zeros((len(cat), len(atoms)), dtype=np.float32)        # catalogue question x atom
    for i, c in enumerate(cat):
        at = c["atoms"]
        if _IN_SUB.search(c["sql"]):                 # stored atoms predate the IN-subquery rule
            try:
                at = decompose(c["sql"], db)[0]
            except Exception:
                pass
        for a in conv(at, c["ops"]):
            if a in pos:
                M[i, pos[a]] = 1
    gold = questions or [(r["question"], r["query"]) for f in ("dev.json", "train_spider.json")
                         for r in _spider(f) if r["db_id"] == name]
    Q = embed_tagged(f"gold_{name}", [q for q, _ in gold])
    G = np.zeros((len(gold), len(atoms)), dtype=bool)
    for i, (_, sql) in enumerate(gold):
        try:
            at, ops, _ = decompose(sql, db)
        except Exception:
            continue
        for a in conv(at, ops):
            if a in pos:
                G[i, pos[a]] = True
    d = dict(db=db, atoms=atoms, cat=cat, C=C, M=M, gold=gold, Q=Q, G=G)
    if not canon:
        text = describe_atoms(db, atoms)
        d["A"] = embed([text[a] for a in atoms])
    V = np.zeros(G.shape, dtype=np.float32)                        # value evidence for filter atoms
    for i, cols in enumerate(value_hits(db, [q for q, _ in gold], cls)):
        for c, w in cols.items():
            if ("filter", c) in pos:
                V[i, pos[("filter", c)]] = w
    d["V"] = V
    return d


# ----------------------------------------------------------------------------- scorers
def s_desc(d):
    return d["Q"] @ d["A"].T


def s_cat(d, fallback=True):
    sims = d["Q"] @ d["C"].T                                       # [q, cat]
    out = np.full((len(sims), d["M"].shape[1]), -1.0, dtype=np.float32)
    for j in range(d["M"].shape[1]):
        rows = d["M"][:, j] > 0
        if rows.any():
            out[:, j] = sims[:, rows].max(1)
    if fallback:                                                   # atoms with no example sentence
        empty = d["M"].sum(0) == 0
        desc = s_desc(d)
        shift = np.median(out[:, ~empty]) - np.median(desc[:, ~empty])
        out[:, empty] = desc[:, empty] + shift
    return out


def s_knn(d, k=10, tau=0.02):
    sims = d["Q"] @ d["C"].T
    out = np.zeros((len(sims), d["M"].shape[1]), dtype=np.float32)
    for i, s in enumerate(sims):
        top = np.argsort(-s)[:k]
        w = np.exp((s[top] - s[top].max()) / tau)
        out[i] = (w / w.sum()) @ d["M"][top]
    return out


def s_cat_centered(d):
    """cat scorer after removing the catalogue mean direction (database-specific common component)."""
    mu = d["C"].mean(0)
    n = lambda x: (x - mu) / np.linalg.norm(x - mu, axis=1, keepdims=True)
    e = dict(d, Q=n(d["Q"]), C=n(d["C"]))
    return s_cat(e, False)


def s_ridge(d, lam=1.0, center=True):
    """Linear probe fitted on the catalogue only: question embedding -> atom presence."""
    mu = d["C"].mean(0) if center else 0
    X, Y = d["C"] - mu, d["M"]
    K = X @ X.T
    alpha = np.linalg.solve(K + lam * np.eye(len(K)), Y - Y.mean(0))
    return (d["Q"] - mu) @ X.T @ alpha + Y.mean(0)


def zrow(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


# ----------------------------------------------------------------------------- metrics
def metrics(data: list[dict], scorer) -> dict:
    """Pooled over databases. within@k: rank of each gold atom among atoms of its own kind.
    rprec: overlap of the top-|gold| atoms with gold. exact: top-|gold| equals gold."""
    within = collections.defaultdict(list)
    rprec, exact, n = [], [], 0
    for d in data:
        S = scorer(d)
        kind = np.array([a[0] for a in d["atoms"]])
        for s, g in zip(S, d["G"]):
            if not g.any():
                continue
            n += 1
            s = s - 1e-6 * g                      # ties are broken against the gold atoms
            top = np.argsort(-s)[:g.sum()]
            hit = g[top].sum()
            rprec.append(hit / g.sum())
            exact.append(hit == g.sum())
            for j in np.flatnonzero(g):
                same = kind == kind[j]
                within[kind[j]].append(int((s[same & ~g] >= s[j]).sum()))
    allr = np.concatenate([np.array(v) for v in within.values()])
    out = {"n": n, "rprec": float(np.mean(rprec)), "exact": float(np.mean(exact))}
    for k in (1, 3, 5):
        out[f"within@{k}"] = float((allr < k).mean())
    for kd in KINDS:
        if within[kd]:
            out[f"{kd}@1"] = float((np.array(within[kd]) < 1).mean())
    return out


def report(data, scorers: dict) -> None:
    keys = ["rprec", "exact", "within@1", "within@3", "within@5"] + [f"{k}@1" for k in KINDS]
    print(f"{'method':28s}" + "".join(f"{k:>10s}" for k in keys))
    for name, fn in scorers.items():
        m = metrics(data, fn)
        print(f"{name:28s}" + "".join(f"{m.get(k, float('nan')):10.1%}" for k in keys))


if __name__ == "__main__":
    args = sys.argv[1:]
    catalogue, canon = build, False
    while args and args[0].startswith("--"):
        if args[0] == "--expanded":
            from expand import expand as catalogue
        canon |= args[0] == "--canon"
        args = args[1:]
    data = [load(n, catalogue, canon) for n in args or ["concert_singer"]]
    covered = np.mean([(d["M"].sum(0) > 0)[d["G"].any(0)].mean() for d in data])
    print(f"catalogue questions: {sum(len(d['cat']) for d in data)}; atoms: {sum(len(d['atoms']) for d in data)}; "
          f"gold atoms that have at least one catalogue sentence: {covered:.1%}")
    scorers = {} if canon else {"desc": s_desc}
    scorers.update({
        "cat (max)": lambda d: s_cat(d, False),
        "knn k=30 tau=.05": lambda d: s_knn(d, 30, 0.05),
        "ridge lam=.1": lambda d: s_ridge(d, 0.1),
        "ridge lam=.3": lambda d: s_ridge(d, 0.3),
        "ridge lam=1": lambda d: s_ridge(d, 1.0),
        "ridge .3 + value .2": lambda d: s_ridge(d, 0.3) + 0.2 * d["V"],
        "ridge .3 + value .5": lambda d: s_ridge(d, 0.3) + 0.5 * d["V"],
        "ridge .3 + value 1": lambda d: s_ridge(d, 0.3) + 1.0 * d["V"],
    })
    report(data, scorers)
