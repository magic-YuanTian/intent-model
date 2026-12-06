"""Supervised ambiguity classifier (TriageSQL-style, Zhang et al. 2020): a DeBERTa-v3-base cross-encoder
reads (question, serialized schema) and predicts ambiguous / clear. Trained on the DEV split items
(original questions + disambiguated rewrites), evaluated on the HELD-OUT split. Same query-time cost
as our method: one small-model pass, no LLM.

    python xclf_baseline.py
"""
from __future__ import annotations

import json
import random

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from baselines_amb import items
from base_intents import load_database
from vector_index import CACHE

DEV = "cuda"
MODEL = "microsoft/deberta-v3-base"
MAX_LEN = 512


def schema_str(name: str) -> str:
    db = load_database(name)
    return " | ".join(f"{t}: " + ", ".join(c.name for c in db.columns.values() if c.table == t) for t in db.tables)


class Clf(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL)
        self.head = nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, **b):
        return self.head(self.enc(**b).last_hidden_state[:, 0]).squeeze(-1)


def main(epochs=10, bs=16, lr=3e-5, seed=0):
    torch.manual_seed(seed); random.seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    allv, te = items("dev"), items("heldout")
    vnames = sorted({r["db"] for r in allv})
    val_dbs = set(random.Random(seed).sample(vnames, 3))           # validation variants for early stopping
    tr = [r for r in allv if r["db"] not in val_dbs]
    va = [r for r in allv if r["db"] in val_dbs]
    sch = {r["db"]: schema_str(r["db"]) for r in allv + te}
    enc = lambda rs: tok([r["q"] for r in rs], [sch[r["db"]] for r in rs], truncation="only_second",
                         max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEV)
    net = Clf().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    pos = sum(r["label"] for r in tr)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr) - pos) / pos, device=DEV))
    for ep in range(epochs):
        random.shuffle(tr)
        net.train()
        for i in range(0, len(tr), bs):
            b = tr[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(**enc(b))
            loss = lossf(lg.float(), torch.tensor([float(r["label"]) for r in b], device=DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vs = []
            for i in range(0, len(va), 64):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vs += torch.sigmoid(net(**enc(va[i:i + 64])).float()).cpu().tolist()
        vy = np.array([r["label"] for r in va]); vp = np.array(vs) > 0.5
        vf1 = 2 * (vp & vy).sum() / max(vp.sum() + vy.sum(), 1)
        print(f"epoch {ep} loss {loss.item():.3f} val F1 {vf1:.3f}", flush=True)
        if ep == 0 or vf1 > best[0]:
            best = (vf1, {k: v.detach().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    print("best val F1", round(best[0], 3))
    net.eval()
    for split, rows in (("dev", items("dev")), ("heldout", te)):
        scores = []
        with torch.no_grad():
            for i in range(0, len(rows), 64):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    scores += torch.sigmoid(net(**enc(rows[i:i + 64])).float()).cpu().tolist()
        for r, s in zip(rows, scores):
            r["score"] = s
        json.dump(rows, open(CACHE / f"bl_rows_xclf_deberta_{split}.json", "w"))
    y = np.array([r["label"] for r in te]); s = np.array([r["score"] for r in te])
    print("held-out: accuracy at 0.5", ((s > 0.5) == y).mean())


if __name__ == "__main__":
    main()
