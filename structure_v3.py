"""Structure model trained on real Spider-train questions PLUS the LLM-written catalogues.

The catalogues of all databases (train and evaluation ones) are labelled for free: each catalogue
question comes with its SQL, hence with its slot counts. No gold question of an evaluation database
is used. Real questions are up-weighted because they are far fewer.

    python structure_v3.py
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
from predict import CATALOGUES, slot_index
from structure_mlp import DEV, Net, predict

NS, MC = len(structure.SLOTS), structure.MAX_COUNT


def counts(mask: np.ndarray, slots: np.ndarray) -> np.ndarray:
    return np.stack([np.minimum(np.bincount(slots[m], minlength=NS), MC) for m in mask])


def gather(cat="full"):
    path = structure.CACHE / f"structure_v4_data_{cat}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    sp = json.load(open(structure.CACHE / "splits.json"))
    Xc, Yc, dev = [], [], {}
    for name in sp["train"] + sp["dev"]:
        if not ok(name, cat):
            continue
        d = load(name, CATALOGUES[cat], canon=True)
        slots = slot_index(d["atoms"])
        Xc.append(d["C"]); Yc.append(counts(d["M"] > 0, slots))
        if name in sp["dev"]:
            keep = d["G"].any(1)
            dev[name] = (d["Q"][keep], counts(d["G"][keep], slots))
    out = (np.concatenate(Xc), np.concatenate(Yc), dev)
    pickle.dump(out, open(path, "wb"), protocol=4)
    return out


def fit(Xr, Yr, Xc, Yc, real_weight=5.0, epochs=12, seed=0, lr=5e-4):
    torch.manual_seed(seed)
    net = Net().to(DEV)
    X = torch.tensor(np.concatenate([Xr, Xc]), device=DEV)
    Y = torch.tensor(np.concatenate([Yr, Yc]), device=DEV, dtype=torch.long)
    w = torch.cat([torch.full((len(Xr),), real_weight), torch.ones(len(Xc))]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * (len(X) // 256 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr * 4, total_steps=steps)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(X), device=DEV).split(256):
            loss = nn.functional.cross_entropy(net(X[idx]).flatten(0, 1), Y[idx].flatten(),
                                               label_smoothing=0.05, reduction="none")
            loss = (loss.view(len(idx), NS).mean(1) * w[idx]).sum() / w[idx].sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


def model(cat="full", n_seeds=3):
    """Real questions of the calibration databases (splits.json "train") are held out, so that the
    calibrator sees structure features of the same quality at training time and at test time."""
    path = structure.CACHE / f"structure_v4_{cat}.pt"
    if path.exists():
        nets = []
        for sd in torch.load(path):
            n = Net().to(DEV); n.load_state_dict(sd); nets.append(n.eval())
        return nets
    held = set(json.load(open(structure.CACHE / "splits.json"))["train"])
    qs, ids, Yr, _ = structure.train_set()
    keep = np.array([i not in held for i in ids])
    Xr = structure.embed_matrix("spider_train", qs)[keep]
    Xc, Yc, _ = gather(cat)
    nets = [fit(Xr, Yr[keep], Xc, Yc, seed=s) for s in range(n_seeds)]
    torch.save([n.state_dict() for n in nets], path)
    return nets


if __name__ == "__main__":
    import structure_mlp
    qs, ids, Yr, _ = structure.train_set()
    Xr = structure.embed_matrix("spider_train", qs)
    Xc, Yc, dev = gather()
    Xd = np.concatenate([v[0] for v in dev.values()]); Yd = np.concatenate([v[1] for v in dev.values()])
    print(f"real {len(Xr)}, catalogue {len(Xc)}, dev gold (scoring only) {len(Xd)}")
    def show(tag, nets):
        pred, _ = predict(nets, Xd)
        print(f"{tag:34s} all slots right {(pred == Yd).all(1).mean():.1%}   " +
              "  ".join(f"{s} {a:.1%}" for s, a in zip(structure.SLOTS, (pred == Yd).mean(0))), flush=True)
    show("real only (previous model)", structure_mlp.model())
    for rw in (1.0, 5.0, 20.0):
        show(f"real + catalogues, real weight {rw:g}", [fit(Xr, Yr, Xc, Yc, rw, seed=s) for s in range(2)])
    show("catalogues only", [fit(Xr[:0], Yr[:0], Xc, Yc, seed=s) for s in range(2)])
