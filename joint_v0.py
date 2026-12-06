"""Shared-trunk atom model: one network for all databases, one output slice per database.

The ridge probe of each database sees only that database's ~2800 catalogue questions. Here a
trunk is trained on the catalogues of ALL databases (135k questions) and only the last linear
layer is database-specific, so what is common to all databases (how roles are worded) is learned
once. Gold questions are never used for training.

    python joint.py
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import torch
import torch.nn as nn

import structure
from final import ok
from hybrid import load
from predict import CATALOGUES, predict_sets, slot_index

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NS, MC = len(structure.SLOTS), structure.MAX_COUNT


def gather(cat="full") -> dict:
    path = structure.CACHE / f"joint_data_{cat}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    sp = json.load(open(structure.CACHE / "splits.json"))
    out = {}
    for name in sp["train"] + sp["dev"]:
        if ok(name, cat):
            d = load(name, CATALOGUES[cat], canon=True)
            out[name] = dict(C=d["C"], M=d["M"] > 0, Q=d["Q"], G=d["G"], V=d["V"], atoms=d["atoms"],
                             slots=slot_index(d["atoms"]), dev=name in sp["dev"])
    pickle.dump(out, open(path, "wb"), protocol=4)
    return out


class Joint(nn.Module):
    def __init__(self, n_out, d=3072, h=1536, p=0.3):
        super().__init__()
        self.body = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, h), nn.GELU(), nn.Dropout(p),
                                  nn.Linear(h, h), nn.GELU(), nn.Dropout(p))
        self.skip = nn.Linear(d, h, bias=False)
        self.head = nn.Linear(h, n_out)

    def forward(self, x):
        return self.head(self.body(x) + self.skip(x))


def fit(data: dict, epochs=15, seed=0, lr=3e-4, pos_weight=3.0):
    torch.manual_seed(seed)
    names = sorted(data)
    off = np.cumsum([0] + [len(data[n]["atoms"]) for n in names])
    X = torch.tensor(np.concatenate([data[n]["C"] for n in names]), device=DEV)
    db = torch.tensor(np.concatenate([np.full(len(data[n]["C"]), i) for i, n in enumerate(names)]), device=DEV)
    Y = torch.zeros((len(X), off[-1]), dtype=torch.bool, device=DEV)
    mask = torch.zeros((len(names), off[-1]), dtype=torch.bool, device=DEV)
    row = 0
    for i, n in enumerate(names):
        m = torch.tensor(data[n]["M"], device=DEV)
        Y[row:row + len(m), off[i]:off[i + 1]] = m
        mask[i, off[i]:off[i + 1]] = True
        row += len(m)
    net = Joint(int(off[-1])).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr * 4, total_steps=epochs * (len(X) // 256 + 1))
    pw = torch.tensor(pos_weight, device=DEV)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(X), device=DEV).split(256):
            m = mask[db[idx]]
            loss = nn.functional.binary_cross_entropy_with_logits(net(X[idx]), Y[idx].float(),
                                                                  pos_weight=pw, reduction="none")
            loss = (loss * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net, {n: (int(off[i]), int(off[i + 1])) for i, n in enumerate(names)}


@torch.no_grad()
def scores(models, name: str, Q: np.ndarray) -> np.ndarray:
    """Mean logit over the ensemble, for the atoms of one database."""
    X = torch.tensor(Q, device=DEV)
    return torch.stack([net(X)[:, sl[name][0]:sl[name][1]] for net, sl in models]).mean(0).cpu().numpy()


def models(cat="full", n_seeds=2):
    path = structure.CACHE / f"joint_{cat}.pt"
    data = gather(cat)
    if path.exists():
        out = []
        for sd, sl in torch.load(path):
            net = Joint(sd["head.weight"].shape[0]).to(DEV); net.load_state_dict(sd); out.append((net.eval(), sl))
        return out
    out = [fit(data, seed=s) for s in range(n_seeds)]
    torch.save([(n.state_dict(), sl) for n, sl in out], path)
    return out


def ridge(C, M, Q, lam=0.3):
    mu = C.mean(0); X = C - mu; Y = M.astype(np.float32)
    al = np.linalg.solve(X @ X.T + lam * np.eye(len(X), dtype=np.float32), Y - Y.mean(0))
    return (Q - mu) @ X.T @ al + Y.mean(0)


if __name__ == "__main__":
    data = gather()
    ms = models()
    z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
    res = {k: 0 for k in ("ridge", "joint", "ridge+joint")}
    n = 0
    for name, d in data.items():
        if not d["dev"]:
            continue
        G, slots = d["G"], d["slots"]
        keep = G.any(1)
        true = np.stack([np.minimum(np.bincount(slots[g], minlength=NS), MC) for g in G])
        R = ridge(d["C"], d["M"], d["Q"])
        J = scores(ms, name, d["Q"])
        for k, S in (("ridge", R + 0.2 * d["V"]), ("joint", J + 2.0 * d["V"]), ("ridge+joint", z(R) + z(J) + 1.0 * d["V"])):
            res[k] += (predict_sets(S, true, slots) == G).all(1)[keep].sum()
        n += keep.sum()
    print(f"dev n={n}, exact with true structure:  " + "   ".join(f"{k} {v / n:.1%}" for k, v in res.items()))