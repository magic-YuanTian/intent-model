"""Cross-encoder scorer: (question, schema item) -> which roles the question asks of that item.

Stage 2 of a retrieve-then-rerank pipeline. A single question vector cannot say whether a column
is shown, constrained or grouped; a cross-encoder reads the question and the column together,
token by token. One forward pass scores all roles of one item:

    item  : a canonical column, a table ("T.*"), or the whole result ("*")
    roles : select, filter, group, order, extreme, agg:count, agg:sum, agg:avg, table, count

Training data: real Spider-train questions of databases NOT used to fit the calibrator, plus the
LLM-written catalogues of the calibration databases. No evaluation database is seen in training.

    python xenc.py train
    python xenc.py eval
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

import structure
from base_intents import enumerate_base_intents, load_database
from canon import canonical, canonical_space, column_classes
from coverage import decompose
from hybrid import _spider

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = "microsoft/deberta-v3-base"
ROLES = ("select", "filter", "group", "order", "extreme", "agg:count", "agg:sum", "agg:avg", "table", "count")
MAX_LEN = 160


def locate(atom: tuple) -> tuple[str, int]:
    """atom -> (item key, role index)."""
    if atom[0] == "count":
        return "*", ROLES.index("count")
    if atom[0] == "table":
        return atom[1] + ".*", ROLES.index("table")
    if atom[0] == "agg":
        return atom[2], ROLES.index("agg:" + atom[1])
    return atom[1], ROLES.index(atom[0])


class Schema:
    """Items of one database, their texts, and the map between atoms and (item, role)."""

    def __init__(self, name: str):
        self.name = name
        self.db = db = load_database(name)
        self.cls = cls = column_classes(db)
        self.atoms = canonical_space([a for a in enumerate_base_intents(db) if a[0] != "value"], cls)
        self.pos = {a: i for i, a in enumerate(self.atoms)}
        members: dict[str, list[str]] = {}
        for k in db.columns:
            members.setdefault(cls.get(k, k), []).append(k)
        self.items, self.text = [], {}
        for a in self.atoms:
            key, _ = locate(a)
            if key not in self.text:
                self.items.append(key)
                self.text[key] = self._describe(key, members)
        self.index = {k: i for i, k in enumerate(self.items)}
        self.valid = np.zeros((len(self.items), len(ROLES)), dtype=bool)
        self.atom_at = -np.ones((len(self.items), len(ROLES)), dtype=int)
        for a, i in self.pos.items():
            key, r = locate(a)
            self.valid[self.index[key], r] = True
            self.atom_at[self.index[key], r] = i

    def _describe(self, key: str, members) -> str:
        db = self.db
        if key == "*":
            return "the number of rows in the result"
        table, col = key.split(".", 1)
        if col == "*":
            cols = [c.name for c in db.columns.values() if c.table == table][:12]
            return f"table {table} | one row per {table} | columns: {', '.join(cols)}"
        c = db.columns[key]
        vals = ", ".join(str(v)[:25] for v in c.samples[:4])
        also = [m for m in members.get(key, []) if m != key]
        return (f"table {table} | column {col} ({c.type or 'text'}) | values: {vals}"
                + (f" | same as {', '.join(also)}" if also else ""))

    def targets(self, atoms) -> np.ndarray:
        y = np.zeros(self.valid.shape, dtype=np.float32)
        for a in atoms:
            if a in self.pos:
                key, r = locate(a)
                y[self.index[key], r] = 1
        return y


class XEnc(nn.Module):
    def __init__(self, model=MODEL):
        super().__init__()
        self.enc = AutoModel.from_pretrained(model)
        self.head = nn.Linear(self.enc.config.hidden_size, len(ROLES))

    def forward(self, **batch):
        return self.head(self.enc(**batch).last_hidden_state[:, 0])


def gold_atoms(sch: Schema, sql: str):
    try:
        at, ops, _ = decompose(sql, sch.db)
        return canonical(at, ops, sch.cls) & set(sch.pos)
    except Exception:
        return frozenset()


def training_pairs(n_cat_per_db=1500, n_neg=10, seed=0):
    """(question, item text, target [roles], valid [roles]) for training."""
    path = structure.CACHE / "xenc_train.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    rng = random.Random(seed)
    sp = json.load(open(structure.CACHE / "splits.json"))
    held = set(sp["train"])
    examples = []                                   # (schema, question, atoms, weight)
    schemas = {}
    for r in _spider("train_spider.json"):
        if r["db_id"] in held:
            continue
        if r["db_id"] not in schemas:
            try:
                schemas[r["db_id"]] = Schema(r["db_id"])
            except Exception:
                schemas[r["db_id"]] = None
        sch = schemas[r["db_id"]]
        if sch is None:
            continue
        at = gold_atoms(sch, r["query"])
        if at:
            examples += [(sch, r["question"], at)] * 3          # real questions count three times
    import styled
    from final import ok
    for name in sp["train"]:
        if not ok(name, "full"):
            continue
        sch = Schema(name)
        cat = styled.full(name)
        for c in rng.sample(cat, min(n_cat_per_db, len(cat))):
            at = gold_atoms(sch, c["sql"])
            if at:
                examples.append((sch, c["question"], at))
    pairs = []
    for sch, q, at in examples:
        y = sch.targets(at)
        posi = set(np.flatnonzero(y.any(1)))
        tabs = {sch.items[i].split(".")[0] for i in posi if sch.items[i] != "*"}
        hard = [i for i, k in enumerate(sch.items) if i not in posi and k.split(".")[0] in tabs]
        easy = [i for i, k in enumerate(sch.items) if i not in posi and k.split(".")[0] not in tabs]
        neg = rng.sample(hard, min(len(hard), n_neg * 2 // 3))
        neg += rng.sample(easy, min(len(easy), n_neg - len(neg)))
        for i in list(posi) + neg + ([sch.index["*"]] if sch.index["*"] not in posi else []):
            pairs.append((q, sch.text[sch.items[i]], y[i], sch.valid[i]))
    rng.shuffle(pairs)
    pickle.dump(pairs, open(path, "wb"), protocol=4)
    return pairs


def train(epochs=1, bs=48, lr=2e-5, out="xenc.pt"):
    pairs = training_pairs()
    print(f"{len(pairs)} training pairs", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    net = XEnc().to(DEV)
    core = net
    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * (len(pairs) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.06, anneal_strategy="linear")
    scaler = torch.amp.GradScaler()
    net.train()
    step = 0
    for _ in range(epochs):
        for i in range(0, len(pairs) - bs + 1, bs):
            b = pairs[i:i + bs]
            enc = tok([x[0] for x in b], [x[1] for x in b], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(DEV)
            y = torch.tensor(np.stack([x[2] for x in b]), device=DEV)
            v = torch.tensor(np.stack([x[3] for x in b]), device=DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(**enc)
            loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
            loss = (loss * v).sum() / v.sum().clamp(min=1)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            step += 1
            if step % 500 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f}", flush=True)
    torch.save(core.state_dict(), structure.CACHE / out)
    return core


_NET = None


@torch.no_grad()
def score(name: str, questions: list[str], tag: str = "gold") -> np.ndarray:
    """Logits [question, atom] for the canonical atoms of a database (cached)."""
    global _NET
    import hashlib
    h = hashlib.sha1("\x00".join(questions).encode()).hexdigest()[:10]
    path = structure.CACHE / f"xenc_{tag}_{name}_{h}.npy"
    if path.exists():
        return np.load(path)
    if _NET is None:
        net = XEnc().to(DEV)
        net.load_state_dict(torch.load(structure.CACHE / "xenc.pt"))
        _NET = (net.eval(), AutoTokenizer.from_pretrained(MODEL))
    net, tok = _NET
    sch = Schema(name)
    out = np.full((len(questions), len(sch.atoms)), -20.0, dtype=np.float32)
    pairs = [(qi, ii) for qi in range(len(questions)) for ii in range(len(sch.items))]
    for s in range(0, len(pairs), 256):
        b = pairs[s:s + 256]
        enc = tok([questions[q] for q, _ in b], [sch.text[sch.items[i]] for _, i in b], truncation=True,
                  max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = net(**enc).float().cpu().numpy()
        for (q, i), row in zip(b, lg):
            ok_ = sch.valid[i]
            out[q, sch.atom_at[i][ok_]] = row[ok_]
    np.save(path, out)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "train_dp":
        train(bs=192, lr=4e-5, out="xenc_dp.pt")
    else:
        from predict import predict_sets, slot_index
        NS, MC = len(structure.SLOTS), structure.MAX_COUNT
        D = pickle.load(open(structure.CACHE / "dev_dump_full.pkl", "rb"))
        res = {"probe": 0, "cross-encoder": 0, "both": 0}
        n = 0
        z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
        for d in D:
            sch = Schema(d["name"])
            assert sch.atoms == [tuple(a) for a in d["atoms"]]
            X = score(d["name"], [q for q, _ in d["gold"]])
            G = np.zeros((len(d["gold"]), len(sch.atoms)), dtype=bool)
            for i, (_, sql) in enumerate(d["gold"]):
                for a in gold_atoms(sch, sql):
                    G[i, sch.pos[a]] = True
            keep = G.any(1)
            slots = slot_index(sch.atoms)
            true = np.stack([np.minimum(np.bincount(slots[g], minlength=NS), MC) for g in G])
            R = d["R"] + 0.2 * d["V"]
            for k, S in (("probe", R), ("cross-encoder", X), ("both", z(R) + z(X))):
                res[k] += (predict_sets(S, true, slots) == G).all(1)[keep].sum()
            n += keep.sum()
        print(f"dev n={n}, exact with true structure: " + "   ".join(f"{k} {v / n:.1%}" for k, v in res.items()))
