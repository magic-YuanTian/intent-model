"""Relevance of an exclusive group to a question: a small cross-encoder (no LLM online).

The intent model was fitted on questions that name one specific column, so a question that uses
a broader word ("the chef", "compensation") gets a low probability for every member of its group.
This model reads (question, group) and answers one thing: is the question about this group at
all - whether it names a member, all members, or only the broader notion.

Training uses Spider-TRAIN databases only (disjoint from every evaluation database):
  positive  the either / only / both example questions an LLM wrote offline for the group
            (either_both.gen), and Spider-train / catalogue questions whose SQL uses a member
  negative  real Spider-train questions and catalogue questions whose SQL uses no member,
            and example questions of other groups with no member in common
Each source supplies as many positives as negatives, so writing style is not a cue. Joined
questions (a group example plus an unrelated question) teach that a question can be about a
group while also asking for other things.
No benchmark label and no question of an evaluation database is used.

    python group_rel.py train            # ~10 min on one GPU, writes .cache/group_rel.pt
    python group_rel.py score            # adds relevance for every split, .cache/group_rel_scores.pkl
"""
from __future__ import annotations

import json
import pickle
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

import either_both as EB
from base_intents import SPIDER, load_database
from canon import column_classes
from vector_index import CACHE

DEV = "cuda"
MODEL = "microsoft/deberta-v3-base"
MAX_LEN = 128


def group_text(g: dict) -> str:
    names = [m.replace("_", " ").replace(".", " . ") for m in g["members"]]
    phrase = str(g.get("phrase") or " / ".join(g.get("phrases", [])))
    return f"{g.get('kind', 'columns')}: " + " | ".join(names) + (f" ; words: {phrase}" if phrase else "")


def key(members) -> str:
    return "|".join(sorted(members))


def touches(used: set[str], members: list[str], cls: dict) -> bool:
    """used: canonical columns of a query. A member matches as a column or as a table."""
    tabs = {u.split(".")[0] for u in used}
    return any((cls.get(m, m) in used) if "." in m else (m in tabs) for m in members)


def used_columns(sql: str, db, cls) -> set[str] | None:
    from coverage import decompose
    try:
        at = decompose(sql, db)[0]
    except Exception:
        return None
    cols = {x for a in at if a[0] != "join" for x in a[1:] if isinstance(x, str) and "." in x}
    return {cls.get(c, c) for c in cols} | cols


def join(a: str, b: str, rng) -> str:
    """Two questions as one request."""
    a = a.strip().rstrip("?.!")
    b = b.strip()
    b = b[:1].lower() + b[1:] if not b[:2].isupper() else b
    return a + rng.choice((", and ", " and also ", "; also, ", ", along with: ")) + b


def training_pairs(seed: int = 0, n_neg: int = 16, n_far: int = 4, n_mix: int = 10) -> list[tuple[str, str, int]]:
    rng = random.Random(seed)
    gold = {}
    for r in json.load(open(SPIDER / "train_spider.json")):
        gold.setdefault(r["db_id"], []).append((r["question"], r["query"]))
    out = []
    for name in EB.group("spider"):
        gs = [g for g in EB.gen(name) if len(g.get("members", [])) >= 2]
        if not gs:
            continue
        db = load_database(name)
        cls = column_classes(db)
        real = [(q, used_columns(sql, db, cls)) for q, sql in gold.get(name, [])]
        real = [(q, u) for q, u in real if u is not None]
        p = CACHE / f"catalogue3_{name}.json"
        cat = json.load(open(p)) if p.exists() else []
        cat = [(c["question"], used_columns(c["sql"], db, cls)) for c in rng.sample(cat, min(150, len(cat)))]
        cat = [(q, u) for q, u in cat if u is not None]
        ex = [[str(q) for q in g.get("either", []) + g.get("both", []) + [x for v in g["only"].values() for x in v] if str(q).strip()]
              for g in gs]
        tabs = [{m.split(".")[0] for m in g["members"]} for g in gs]
        pool = real + cat
        for i, g in enumerate(gs):
            t = group_text(g)
            # the two sources (LLM-written examples, questions with SQL) each supply positives and
            # negatives in equal numbers, so the writing style of a question says nothing
            sp = [q for q, u in pool if touches(u, g["members"], cls)]
            sn = [q for q, u in pool if not touches(u, g["members"], cls)]
            k = min(len(sp), len(sn), n_neg)
            far = [q for j in range(len(gs)) if j != i and not (tabs[i] & tabs[j]) for q in ex[j]]
            near = [q for j in range(len(gs)) if j != i and (tabs[i] & tabs[j])
                    and not (set(g["members"]) & set(gs[j]["members"])) for q in ex[j]]
            neg = rng.sample(far, min(len(far), len(ex[i]) - n_far)) + rng.sample(near, min(len(near), n_far))
            out += [(q, t, 1) for q in ex[i][:max(len(neg), 6)]] + [(q, t, 0) for q in neg]
            out += [(q, t, 1) for q in rng.sample(sp, k)] + [(q, t, 0) for q in rng.sample(sn, k)]
            # a question may ask about several things at once: a group example joined with an
            # unrelated question is still about the group; two unrelated questions joined are not
            others = far + sn
            if len(others) >= 2 and ex[i]:
                for _ in range(n_mix):
                    a, b = rng.choice(ex[i]), rng.choice(others)
                    out.append((join(*((a, b) if rng.random() < 0.5 else (b, a)), rng), t, 1))
                    out.append((join(*rng.sample(others, 2), rng), t, 0))
    rng.shuffle(out)
    return out


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL)
        self.head = nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, **b):
        return self.head(self.enc(**b).last_hidden_state[:, 0]).squeeze(-1)


def train(epochs: int = 3, bs: int = 32, lr: float = 2e-5, seed: int = 0):
    torch.manual_seed(seed)
    data = training_pairs(seed)
    print(f"{len(data)} pairs, {np.mean([y for _, _, y in data]):.2%} positive", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    net = Net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * (len(data) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1, anneal_strategy="linear")
    rng = random.Random(seed)
    for ep in range(epochs):
        rng.shuffle(data)
        net.train()
        for i in range(0, len(data) - bs + 1, bs):
            b = data[i:i + bs]
            enc = tok([q for q, _, _ in b], [t for _, t, _ in b], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(**enc)
            loss = nn.functional.binary_cross_entropy_with_logits(lg.float(), torch.tensor([float(y) for _, _, y in b], device=DEV))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
        print(f"epoch {ep} loss {loss.item():.3f}", flush=True)
    torch.save(net.state_dict(), CACHE / "group_rel.pt")


@torch.no_grad()
def score_pairs(items: list[tuple[str, str]]) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(MODEL)
    net = Net().to(DEV)
    net.load_state_dict(torch.load(CACHE / "group_rel.pt"))
    net.eval()
    order = np.argsort([len(q) + len(t) for q, t in items])
    out = np.zeros(len(items), dtype=np.float32)
    for i in range(0, len(items), 256):
        idx = order[i:i + 256]
        enc = tok([items[j][0] for j in idx], [items[j][1] for j in idx], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt").to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[idx] = net(**enc).float().cpu().numpy()
    return out


def score_splits():
    """{(db, question, group key): logit} for every question and group of every split."""
    import amb_score as A
    import groups as G
    import unified as U
    items, keys, gs, seen = [], [], {}, set()
    for s in U.SPLITS:
        for r in U.SPLITS[s]():
            n = r["db"]
            if n not in gs:
                gs[n] = [(key(g["members"]), group_text(g)) for g in G.space(n)]
            for k, t in gs[n]:
                if (n, r["q"], k) not in seen:
                    seen.add((n, r["q"], k))
                    items.append((r["q"], t)); keys.append((n, r["q"], k))
    x = score_pairs(items)
    pickle.dump(dict(zip(keys, x.tolist())), open(CACHE / "group_rel_scores.pkl", "wb"))
    print(len(items), "pairs scored")


if __name__ == "__main__":
    train() if sys.argv[1] == "train" else score_splits()
