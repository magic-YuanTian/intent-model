"""Database-independent structure probe.

How many atoms of each kind a question asks for (how many output columns, how many conditions,
is there a count, an average, an extreme, a grouping ...) does not depend on the database. A
probe from the question embedding to these counts is trained once on Spider TRAIN questions
(databases disjoint from the evaluation ones) and reused for every database.

    python structure.py            # trains, caches, prints held-out accuracy
"""
from __future__ import annotations

import collections
import json
import pickle

import numpy as np

from base_intents import SPIDER, load_database
from canon import canonical, column_classes
from coverage import decompose
from vector_index import CACHE, E

SLOTS = ("select", "filter", "group", "order", "extreme", "count", "table",
         "agg:count", "agg:sum", "agg:avg")
MAX_COUNT = 3


def slot_of(atom: tuple) -> str:
    return f"agg:{atom[1]}" if atom[0] == "agg" else atom[0]


def slot_counts(atoms) -> np.ndarray:
    c = collections.Counter(slot_of(a) for a in atoms)
    return np.array([min(c[s], MAX_COUNT) for s in SLOTS])


def embed_matrix(tag: str, texts: list[str]) -> np.ndarray:
    """Embeddings stored as one matrix per tag (the shared npz cache is too slow for 7000 rows)."""
    path = CACHE / f"emb_{tag}.npy"
    if path.exists():
        return np.load(path)
    raise RuntimeError("LLM gateway is disabled in this project (403 since 2026-11-25); do not call it")
    client = E.make_openai_client(E.OPENAI_API_BASE, E.OPENAI_API_KEY, E.OPENAI_API_VERSION)
    out = []
    for i in range(0, len(texts), 256):
        resp = client.embeddings.create(input=texts[i:i + 256], model=E.MODEL_NAME)
        out += [d.embedding for d in resp.data]
    arr = np.asarray(out, dtype=np.float32)
    np.save(path, arr)
    return arr


def embed_tagged(tag: str, texts: list[str]) -> np.ndarray:
    """One matrix per tag, recomputed when the texts change."""
    import hashlib
    h = hashlib.sha1("\x00".join(texts).encode()).hexdigest()[:12]
    for old in CACHE.glob(f"emb_{tag}__*.npy"):
        if old.name != f"emb_{tag}__{h}.npy":
            old.unlink()
    return embed_matrix(f"{tag}__{h}", texts) if texts else np.zeros((0, 3072), np.float32)


def train_set():
    """(questions, db ids, slot-count labels, canonical atom sets) for Spider train."""
    path = CACHE / "train_labels3.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    rows = json.load(open(SPIDER / "train_spider.json"))
    dbs, cls = {}, {}
    qs, ids, ys, sets = [], [], [], []
    for r in rows:
        n = r["db_id"]
        try:
            if n not in dbs:
                dbs[n] = load_database(n)
                cls[n] = column_classes(dbs[n])
            at, ops, _ = decompose(r["query"], dbs[n])
            can = canonical(at, ops, cls[n])
        except Exception:
            continue
        if not can:
            continue
        qs.append(r["question"]); ids.append(n); ys.append(slot_counts(can)); sets.append(can)
    out = (qs, ids, np.array(ys), sets)
    pickle.dump(out, open(path, "wb"))
    return out


class Ridge:
    """Kernel ridge on one-hot count classes, per slot; scores are squashed with a softmax."""

    def __init__(self, X, Y, lam=0.1):
        self.mu = X.mean(0)
        self.X = X - self.mu
        T = np.concatenate([np.eye(MAX_COUNT + 1, dtype=np.float32)[Y[:, j]] for j in range(Y.shape[1])], 1)
        self.b = T.mean(0)
        K = self.X @ self.X.T
        self.W = self.X.T @ np.linalg.solve(K + lam * np.eye(len(K), dtype=np.float32), T - self.b)

    def scores(self, X) -> np.ndarray:                      # [n, slots, MAX_COUNT + 1]
        return ((X - self.mu) @ self.W + self.b).reshape(len(X), len(SLOTS), MAX_COUNT + 1)


def fit(X, Y, lam=0.3):
    return Ridge(X, Y, lam)


def model():
    path = CACHE / "structure_probe.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    qs, ids, Y, _ = train_set()
    m = fit(embed_matrix("spider_train", qs), Y)
    m.X = None                                              # only W is needed at prediction time
    pickle.dump(m, open(path, "wb"))
    return m


def predict(m, X, temp: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Most likely count per slot, and a distribution over counts per slot."""
    s = m.scores(X)
    p = np.exp((s - s.max(-1, keepdims=True)) / temp)
    return s.argmax(-1), p / p.sum(-1, keepdims=True)


if __name__ == "__main__":
    qs, ids, Y, _ = train_set()
    X = embed_matrix("spider_train", qs)
    print(f"{len(qs)} train questions, {len(set(ids))} databases")
    names = sorted(set(ids))
    held = set(names[::5])                                  # hold out every 5th database
    te = np.array([i in held for i in ids])
    for C in (0.03, 0.1, 0.3):
        m = fit(X[~te], Y[~te], C)
        pred, _ = predict(m, X[te])
        acc = (pred == Y[te]).mean(0)
        print(f"lam={C:g}  all slots right: {(pred == Y[te]).all(1).mean():.1%}   " +
              "  ".join(f"{s} {a:.1%}" for s, a in zip(SLOTS, acc)))
    model()
