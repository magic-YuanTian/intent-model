"""Cross-encoder for the either / only / both intents (either_both.py).

Reads (question, concept) where a concept is an everyday phrase plus the columns it could refer to,
and predicts which reading the question takes:

    either     the wording leaves open which column is meant   -> ambiguous
    only       it asks for one of the columns
    both       it asks for all of them together
    unrelated  it is not about this concept

Training data is written offline by an LLM from the schema alone (either_both.gen): no human
question and no benchmark label is used. Online: one small-model pass per concept of the database,
score = max over concepts of P(either). The AMBROSIA few-shot split (databases disjoint from test)
is the dev set: it picks the epoch and the decision threshold.

    python eb_xenc.py spider          # train on Spider-train databases only
    python eb_xenc.py spider+target   # also the LLM-written examples of the dev/test databases
"""
from __future__ import annotations

import json
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

import ambrosia
import either_both as EB
from vector_index import CACHE

DEV = "cuda"
MODEL = "microsoft/deberta-v3-base"
CLASSES = ("either", "only", "both", "unrelated")
MAX_LEN = 160


def concept_text(c: dict) -> str:
    return f"{c.get('phrase', '')}: " + " | ".join(str(k) for k in (c.get("only") or {}))


def pairs(name: str, rng: random.Random, n_unrel: int = 5) -> list[tuple[str, str, int]]:
    """(question, concept text, class) from the LLM-written examples of one database."""
    cs = [c for c in EB.gen(name) if len(c.get("only") or {}) >= 2]
    own = []
    for c in cs:
        qs = [(str(q), 0) for q in c.get("either", [])]
        qs += [(str(q), 1) for v in c["only"].values() for q in v]
        qs += [(str(q), 2) for q in c.get("both", [])]
        own.append(qs)
    out = []
    for i, c in enumerate(cs):
        text = concept_text(c)
        out += [(q, text, y) for q, y in own[i]]
        cols = set(c["only"])
        far = [q for j, o in enumerate(cs) if j != i and len(cols & set(o["only"])) == 0 for q, _ in own[j]]
        out += [(q, text, 3) for q in rng.sample(far, min(n_unrel, len(far)))]
    return out


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL)
        self.head = nn.Linear(self.enc.config.hidden_size, len(CLASSES))

    def forward(self, **b):
        return self.head(self.enc(**b).last_hidden_state[:, 0])


def score_rows(net, tok, rows: list[dict]) -> np.ndarray:
    """max over the database's concepts of P(either | question, concept)."""
    items, owner = [], []
    for i, r in enumerate(rows):
        for c in EB.gen(r["db"]):
            if len(c.get("only") or {}) >= 2:
                items.append((r["question"], concept_text(c)))
                owner.append(i)
    p = []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(items), 128):
            b = items[i:i + 128]
            enc = tok([q for q, _ in b], [t for _, t in b], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p += torch.softmax(net(**enc).float(), -1)[:, 0].cpu().tolist()
    s = np.zeros(len(rows))
    np.maximum.at(s, np.array(owner, dtype=int), np.array(p))
    return s


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from scipy.stats import rankdata
    rk = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_f1_threshold(y, s):
    best = (-1, 0.5)
    for t in np.unique(s):
        p = s >= t
        f = 2 * (p & y).sum() / max(p.sum() + y.sum(), 1)
        best = max(best, (f, float(t)))
    return best[1]


def metrics(y, s, t) -> dict:
    p = s >= t
    tp = (p & y).sum()
    return dict(acc=float((p == y).mean()), prec=float(tp / max(p.sum(), 1)), rec=float(tp / y.sum()),
                f1=float(2 * tp / max(p.sum() + y.sum(), 1)), auroc=auroc(y, s))


def main(variant: str, epochs: int = 4, bs: int = 32, lr: float = 2e-5, seed: int = 0):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    names = EB.group("spider")
    if variant == "spider+target":
        names = names + EB.group("fewshot") + EB.group("test")
    data = [p for n in names for p in pairs(n, rng)]
    print(f"{variant}: {len(names)} databases, {len(data)} training pairs; classes "
          f"{[sum(y == k for _, _, y in data) for k in range(4)]}", flush=True)
    dev = ambrosia.test_rows(split="few_shot_examples")
    test = ambrosia.test_rows()
    yd, yt = np.array([r["label"] for r in dev]), np.array([r["label"] for r in test])
    tok = AutoTokenizer.from_pretrained(MODEL)
    net = Net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * (len(data) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1, anneal_strategy="linear")
    lossf = nn.CrossEntropyLoss()
    best = None
    for ep in range(epochs):
        rng.shuffle(data)
        net.train()
        for i in range(0, len(data) - bs + 1, bs):
            b = data[i:i + bs]
            enc = tok([q for q, _, _ in b], [t for _, t, _ in b], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(**enc)
            loss = lossf(lg.float(), torch.tensor([y for _, _, y in b], device=DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        sd = score_rows(net, tok, dev)
        a = auroc(yd, sd)
        print(f"epoch {ep} loss {loss.item():.3f} dev AUROC {a:.3f}", flush=True)
        if best is None or a > best[0]:
            best = (a, ep, sd, score_rows(net, tok, test))
    a, ep, sd, st = best
    t = best_f1_threshold(yd, sd)
    res = dict(variant=variant, epoch=ep, threshold=t, dev=metrics(yd, sd, t), test=metrics(yt, st, t))
    print(json.dumps(res, indent=1))
    tag = variant.replace("+", "_")
    json.dump(res, open(CACHE / f"eb_xenc_{tag}.json", "w"), indent=1)
    json.dump([dict(db=r["db"], q=r["question"], label=bool(r["label"]), kind=r["db_config"], score=float(s))
               for r, s in zip(test, st)], open(CACHE / f"eb_xenc_rows_{tag}_test.json", "w"))
    json.dump([dict(db=r["db"], q=r["question"], label=bool(r["label"]), score=float(s))
               for r, s in zip(dev, sd)], open(CACHE / f"eb_xenc_rows_{tag}_dev.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1])
