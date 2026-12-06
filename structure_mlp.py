"""MLP version of the structure probe (see structure.py). Trained on Spider train embeddings."""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn as nn

from structure import CACHE, MAX_COUNT, SLOTS, embed_matrix, train_set

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Net(nn.Module):
    def __init__(self, d=3072, h=1024, p=0.3):
        super().__init__()
        self.body = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, h), nn.GELU(), nn.Dropout(p),
                                  nn.Linear(h, h), nn.GELU(), nn.Dropout(p))
        self.head = nn.Linear(h, len(SLOTS) * (MAX_COUNT + 1))

    def forward(self, x):
        return self.head(self.body(x)).view(len(x), len(SLOTS), MAX_COUNT + 1)


def fit(X, Y, epochs=40, seed=0, wd=0.05, lr=5e-4):
    torch.manual_seed(seed)
    net = Net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    X, Y = torch.tensor(X, device=DEV), torch.tensor(Y, device=DEV, dtype=torch.long)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr * 4, total_steps=epochs * (len(X) // 128 + 1))
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(X), device=DEV).split(128):
            loss = nn.functional.cross_entropy(net(X[idx]).flatten(0, 1), Y[idx].flatten(), label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


@torch.no_grad()
def predict(nets, X) -> tuple[np.ndarray, np.ndarray]:
    """Ensemble average. Returns (argmax counts [n, slots], probabilities [n, slots, MAX_COUNT+1])."""
    X = torch.tensor(X, device=DEV)
    p = torch.stack([n(X).softmax(-1) for n in nets]).mean(0).cpu().numpy()
    return p.argmax(-1), p


def model(n_seeds=3):
    path = CACHE / "structure_mlp2.pt"
    qs, ids, Y, _ = train_set()
    if path.exists():
        nets = []
        for sd in torch.load(path):
            n = Net().to(DEV); n.load_state_dict(sd); nets.append(n.eval())
        return nets
    X = embed_matrix("spider_train", qs)
    nets = [fit(X, Y, seed=s) for s in range(n_seeds)]
    torch.save([n.state_dict() for n in nets], path)
    return nets


if __name__ == "__main__":
    qs, ids, Y, _ = train_set()
    X = embed_matrix("spider_train", qs)
    names = sorted(set(ids))
    te = np.array([i in set(names[::5]) for i in ids])
    for ep in (20, 40):
        nets = [fit(X[~te], Y[~te], epochs=ep, seed=s) for s in range(2)]
        pred, _ = predict(nets, X[te])
        print(f"epochs={ep}  all slots right: {(pred == Y[te]).all(1).mean():.1%}   " +
              "  ".join(f"{s} {a:.1%}" for s, a in zip(SLOTS, (pred == Y[te]).mean(0))))
    model()
