"""Cross-database calibrator: turn the raw scores of every (question, atom) pair into P(atom is asked).

The per-database probe scores are not comparable across kinds and carry no notion of "how many".
A small network, trained on OTHER databases, reads for each (question, atom) pair a handful of
database-independent features and outputs a probability. Evaluation is leave-one-database-out.

    python stack.py concert_singer pets_1 car_1 world_1 flight_2
"""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn as nn

import structure
import structure_mlp
from hybrid import load, s_cat, s_knn, s_ridge
from pipeline import auroc
from predict import CATALOGUES, slot_index

DEV = structure_mlp.DEV
NS = len(structure.SLOTS)


def features(d, nets, lam=0.3) -> np.ndarray:
    """[q, atom, f] features, all computable online from one question embedding."""
    slots = slot_index(d["atoms"])
    R, K, Cm = s_ridge(d, lam), s_knn(d, 30, 0.05), s_cat(d, False)
    _, P = structure_mlp.predict(nets, d["Q"])                     # [q, slot, count]
    ge = 1 - np.cumsum(P, -1)                                      # ge[..., k] = P(count > k)
    nq, na = R.shape
    F = np.zeros((nq, na, 14 + NS), dtype=np.float32)
    cols = np.array([a[-1] for a in d["atoms"]])
    n_ex = np.log1p(d["M"].sum(0))
    for s in range(NS):
        idx = np.flatnonzero(slots == s)
        if not len(idx):
            continue
        for X, o in ((R, 0), (Cm, 4)):
            x = X[:, idx]
            order = np.argsort(-x, 1)
            rank = np.argsort(order, 1)
            top2 = np.sort(x, 1)[:, ::-1][:, :2] if len(idx) > 1 else np.repeat(x, 2, 1)
            best_other = np.where(rank == 0, top2[:, 1:2], top2[:, 0:1])
            F[:, idx, o] = x
            F[:, idx, o + 1] = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
            F[:, idx, o + 2] = 1 / (1 + rank)
            F[:, idx, o + 3] = x - best_other
            if o == 0:
                r = np.minimum(rank, structure.MAX_COUNT - 1)
                F[:, idx, 9] = np.take_along_axis(ge[:, s, :], r, 1)   # P(slot holds more than rank atoms)
        F[:, idx, 8] = K[:, idx]
        F[:, idx, 10] = ge[:, s, 0:1]
        F[:, idx, 14 + s] = 1
    F[:, :, 11] = d["V"]
    F[:, :, 12] = n_ex
    F[:, :, 13] = d["V"] > 0
    # best probe score of the same column in any other role
    other = np.full((nq, na), -1.0, dtype=np.float32)
    for c in set(cols):
        idx = np.flatnonzero(cols == c)
        if len(idx) > 1:
            x = R[:, idx]
            top2 = np.sort(x, 1)[:, ::-1][:, :2]
            other[:, idx] = np.where(x == top2[:, 0:1], top2[:, 1:2], top2[:, 0:1])
    F = np.concatenate([F, other[..., None]], -1)
    if "X" in d:                                                   # cross-encoder logits (xenc.py)
        X = d["X"]
        E = np.zeros((nq, na, 5), dtype=np.float32)
        E[:, :, 0] = np.clip(X, -12, 12)
        E[:, :, 1] = 1 / (1 + np.exp(-np.clip(X, -12, 12)))
        for s in range(NS):
            idx = np.flatnonzero(slots == s)
            if not len(idx):
                continue
            x = X[:, idx]
            rank = np.argsort(np.argsort(-x, 1), 1)
            top2 = np.sort(x, 1)[:, ::-1][:, :2] if len(idx) > 1 else np.repeat(x, 2, 1)
            E[:, idx, 2] = 1 / (1 + rank)
            E[:, idx, 3] = np.clip(x - np.where(rank == 0, top2[:, 1:2], top2[:, 0:1]), -12, 12)
            E[:, idx, 4] = (x > 0).sum(1, keepdims=True)           # how many atoms of this kind it accepts
        F = np.concatenate([F, E], -1)
    return F


def fit(X, y, epochs=30, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(),
                        nn.Linear(64, 1)).to(DEV)
    X, y = torch.tensor(X, device=DEV), torch.tensor(y, device=DEV, dtype=torch.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(X), device=DEV).split(2048):
            loss = nn.functional.binary_cross_entropy_with_logits(net((X[idx] - mu) / sd).squeeze(1), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()

    @torch.no_grad()
    def predict(Z):
        return torch.sigmoid(net((torch.tensor(Z, device=DEV) - mu) / sd).squeeze(-1)).cpu().numpy()
    return predict


def binary_entropy(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def lodo(names, cat="styled", verbose=True):
    nets = structure_mlp.model()
    data = [load(n, CATALOGUES[cat], canon=True) for n in names]
    feats = [features(d, nets) for d in data]
    rows, tot = [], dict(n=0, exact=0, tp=0, fp=0, fn=0)
    for t, d in enumerate(data):
        X = np.concatenate([f[dd["G"].any(1)].reshape(-1, f.shape[-1])
                            for i, (f, dd) in enumerate(zip(feats, data)) if i != t])
        y = np.concatenate([dd["G"][dd["G"].any(1)].reshape(-1) for i, dd in enumerate(data) if i != t])
        preds = [fit(X, y, seed=s) for s in range(3)]
        P = np.mean([p(feats[t]) for p in preds], 0)
        keep = d["G"].any(1)
        hat, G = P > 0.5, d["G"]
        ex = (hat == G).all(1)
        tot["n"] += keep.sum(); tot["exact"] += ex[keep].sum()
        tot["tp"] += (hat & G)[keep].sum(); tot["fp"] += (hat & ~G)[keep].sum(); tot["fn"] += (~hat & G)[keep].sum()
        H = binary_entropy(P).sum(1)
        conf = np.log(np.maximum(P, 1 - P)).sum(1)                 # log-probability of the predicted set
        for i in np.flatnonzero(keep):
            rows.append(dict(db=names[t], q=d["gold"][i][0], sql=d["gold"][i][1], exact=bool(ex[i]),
                             H=float(H[i]), conf=float(conf[i]),
                             pred=[d["atoms"][j] for j in np.flatnonzero(hat[i])],
                             gold=[d["atoms"][j] for j in np.flatnonzero(G[i])],
                             unsure=sorted(((float(P[i, j]), d["atoms"][j]) for j in range(P.shape[1])
                                            if 0.1 < P[i, j] < 0.9), reverse=True)))
        if verbose:
            print(f"  {names[t]:18s} n={keep.sum():3d} exact {ex[keep].mean():.1%}")
    n = tot["n"]
    p, r = tot["tp"] / (tot["tp"] + tot["fp"]), tot["tp"] / (tot["tp"] + tot["fn"])
    wrong = [not r_["exact"] for r_ in rows]
    print(f"{cat}: n={n} exact {tot['exact'] / n:.1%}  atom P {p:.1%} R {r:.1%} F1 {2 * p * r / (p + r):.1%}   "
          f"AUROC(wrong | entropy) {auroc([r_['H'] for r_ in rows], wrong):.3f}  "
          f"AUROC(wrong | -logp) {auroc([-r_['conf'] for r_ in rows], wrong):.3f}")
    return rows


if __name__ == "__main__":
    import json
    rows = lodo(sys.argv[1:])
    json.dump(rows, open(structure.CACHE / "stack_rows.json", "w"), indent=1)
