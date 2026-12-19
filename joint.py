"""One online model: a single DeBERTa-v3-base encoder with two heads.

    role head (10 logits)   (question, schema item text)        -> which roles the question asks of the item
                                                                   (was the separate cross-encoder, xenc.py)
    read head (3 classes)   (question, group or trigger text)   -> none / named / open
                                                                   (was group_read.py; "none" also replaces the
                                                                   separate group-relevance model)

Both tasks are trained together on the same encoder, with the same data and settings each task had on
its own: xenc.training_pairs() for one epoch at batch 48, group_read.data(seed) for four epochs at batch
32 (set READ_EXTRA / READ_EXTRA_X to add trigger pairs), lr 2e-5, one-cycle schedule.  Batches of the two
tasks are interleaved at random in proportion to their number of steps.

    python joint.py train <seed>         # -> .cache/joint_<JOINT_TAG><seed>.pt
"""
from __future__ import annotations

import functools
import os
import re
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from vector_index import CACHE

MODEL = os.environ.get("JOINT_MODEL", "microsoft/deberta-v3-base")      # larger backbones: set JOINT_MODEL and a new JOINT_TAG
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TAG = os.environ.get("JOINT_TAG", "")
READ_LEN = int(os.environ.get("READ_LEN", "128"))                    # tokens of (question, group text) for the read head
N_ROLES = 10
# Variants of the read model; every default is the released recipe.
LOSS = os.environ.get("JOINT_LOSS", "ce")            # ce | ls (label smoothing 0.1) | focal (gamma 2) | binary (ambiguous against the rest)
RDROP = float(os.environ.get("JOINT_RDROP", "0"))    # R-Drop (Liang et al. 2021): weight of the KL term between two dropout passes
FGM = float(os.environ.get("JOINT_FGM", "0"))        # adversarial step on the word embeddings (Miyato et al. 2017), size of the step
LLRD = float(os.environ.get("JOINT_LLRD", "1"))      # layer-wise learning-rate decay (1 = one rate for every layer)
POOL = os.environ.get("JOINT_POOL", "cls")           # cls | mean
ARCH = os.environ.get("JOINT_ARCH", "cross")         # cross (one pass over question + group) | bi (two towers, vectors combined) | late (two towers + one joint layer)
Q_LEN, T_LEN = 64, 96                                # tokens per tower when the question and the group are encoded separately


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL)
        h = self.enc.config.hidden_size
        self.role = nn.Linear(h, N_ROLES)
        self.read = nn.Linear(4 * h if ARCH == "bi" else h, 3)
        if ARCH == "late":
            self.fuse = nn.TransformerEncoderLayer(h, 8, 4 * h, dropout=0.1, batch_first=True, norm_first=True)

    def pool(self, x, mask):
        if POOL == "mean":
            m = mask.unsqueeze(-1).to(x.dtype)
            return (x * m).sum(1) / m.sum(1).clamp(min=1)
        return x[:, 0]

    def read_logits(self, enc):
        """Logits (none, named, open) for a batch made by enc_read."""
        if ARCH == "cross":
            return self.read(self.pool(self.enc(**enc).last_hidden_state, enc["attention_mask"]))
        q, t = self.enc(**enc["q"]).last_hidden_state, self.enc(**enc["t"]).last_hidden_state
        if ARCH == "bi":                             # two vectors, combined as in Sentence-BERT: u, v, |u - v|, u * v
            u, v = self.pool(q, enc["q"]["attention_mask"]), self.pool(t, enc["t"]["attention_mask"])
            return self.read(torch.cat([u, v, (u - v).abs(), u * v], -1))
        x = torch.cat([q, t], 1); m = torch.cat([enc["q"]["attention_mask"], enc["t"]["attention_mask"]], 1)
        return self.read(self.fuse(x.float(), src_key_padding_mask=(m == 0))[:, 0])      # late: one joint layer over both token sequences

    def forward(self, task: str, **batch):
        x = self.enc(**batch).last_hidden_state[:, 0]
        if task == "scl":                            # read logits and the pooled vector, for the contrastive batches
            return self.read(x), x
        return self.role(x) if task == "role" else self.read(x)


GROUP_FMT = os.environ.get("GROUP_FMT", "")                          # "num": numbered interpretations instead of "a | b"


def fmt(t: str) -> str:
    """'columns: a | b ; words: w' -> 'columns ; interpretation 1: a ; interpretation 2: b ; words: w' (rule groups: the list
    after 'readings:'). Only the list of interpretations is rewritten; any context after the next ' ; ' is kept."""
    if GROUP_FMT != "num" or " | " not in t:
        return t
    head, _, rest = t.partition(" ; readings: ") if " ; readings: " in t else t.partition(": ")
    lst, sep, tail = rest.partition(" ; ")
    items = lst.split(" | ")
    return head + " ; " + " ; ".join(f"interpretation {i + 1}: {x}" for i, x in enumerate(items)) + sep + tail


def enc_read(tok, qs, ts):
    ts = [fmt(t) for t in ts]
    if ARCH == "cross":
        return tok(qs, ts, truncation=True, max_length=READ_LEN, padding=True, return_tensors="pt").to(DEV)
    return dict(q=tok(qs, truncation=True, max_length=Q_LEN, padding=True, return_tensors="pt").to(DEV),
                t=tok(ts, truncation=True, max_length=T_LEN, padding=True, return_tensors="pt").to(DEV))


def read_loss(lg, y):
    if LOSS == "ls":
        return nn.functional.cross_entropy(lg, y, label_smoothing=0.1)
    if LOSS == "focal":
        ce = nn.functional.cross_entropy(lg, y, reduction="none")
        return ((1 - torch.exp(-ce)) ** 2 * ce).mean()
    if LOSS == "binary":                             # class 1 (named) is never a target: ambiguous against everything else
        return nn.functional.cross_entropy(lg, torch.where(y == 2, 2, 0))
    return nn.functional.cross_entropy(lg, y)


def path(seed: int):
    return CACHE / f"joint_{TAG}{seed}.pt"


def pair_sites(B: list, seed: int) -> list:
    """Sites that have both an open question and a question naming one reading: [(text, opens, nameds)].
    Trigger rows of the read data are grouped by their site text; element groups come from the real
    question and its minimal open rewrite (the same pairs group_read.data uses, one shared group text)."""
    import collections, pickle
    import group_read as RD
    by = collections.defaultdict(lambda: (set(), set()))
    for q, t, y in B:
        if y:
            by[t][2 - y].add(q)                      # [0] open, [1] named
    out = [(t, sorted(o), sorted(n)) for t, (o, n) in sorted(by.items()) if o and n]
    rng = random.Random(seed)
    for x in pickle.load(open(CACHE / "real_rewrites_strong.pkl", "rb")).values():
        if x["vague"] and x.get("by") and x["vague"].strip().lower() != x["q"].strip().lower():
            ph = x["phrase"].split(" / ", 1)[1] if " / " in x["phrase"] else x["phrase"]
            out.append((RD.gtext(x["members"], x["kind"], ph, rng), [x["vague"]], [x["q"]]))
    return out


def scl_sites(B: list, seed: int) -> list:
    """pair_sites plus, per site, the questions that do not concern it: [(text, opens, nameds, nones)]."""
    none = {}
    for q, t, y in B:
        if y == 0:
            none.setdefault(t, set()).add(q)
    return [(t, o, n, sorted(none.get(t, ()))) for t, o, n in pair_sites(B, seed)]


def supcon(x: torch.Tensor, y: torch.Tensor, temp: float) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al. 2020) on L2-normalised vectors; every other row with the
    same label is a positive, all other rows are negatives."""
    z = nn.functional.normalize(x.float(), dim=-1)
    sim = z @ z.T / temp
    eye = torch.eye(len(y), dtype=torch.bool, device=y.device)
    logp = sim - torch.logsumexp(sim.masked_fill(eye, -1e9), 1, keepdim=True)
    pos = (y[:, None] == y[None]) & ~eye
    return (-(logp * pos).sum(1) / pos.sum(1).clamp(min=1))[pos.any(1)].mean()


# Sentences that only say how the answer should be shown.  With QSUFFIX=p a training question gets one of them appended
# with probability p; the label does not change.  Real questions often end with such a request.
FORMAT_TAILS = ["Show the results in a single table.", "Put everything in one list.", "Give me the answer as a table.",
                "Please display it as one table.", "List them all in one result.", "I want it all in one view.",
                "Display the output together.", "Return a single result set.", "Show it to me in a list.",
                "Present them in the same table.", "Just one table please.", "Output everything at once."]


def with_tail(q: str, rng: random.Random, p: float) -> str:
    if p <= 0 or rng.random() >= p:
        return q
    q = q.rstrip()
    return (q if q[-1:] in ".?!" else q + ".") + " " + rng.choice(FORMAT_TAILS)


def train(seed: int, lr: float = 2e-5, bs_role: int = 48, bs_read: int = 32, read_epochs: int = 4) -> None:
    q_tail = float(os.environ.get("QSUFFIX", "0"))     # 0 (default) is the recipe of joint_AW10
    pair_w, margin, bs_pair = float(os.environ.get("PAIR_W", "0")), float(os.environ.get("PAIR_MARGIN", "4")), 16
    import group_read as RD
    import xenc
    tseed = int(os.environ.get("JOINT_TORCH_SEED", seed))      # another training run on the same data (run-to-run spread)
    torch.manual_seed(tseed)
    rng = random.Random(tseed)
    A = [] if os.environ.get("NO_ROLE") == "1" else list(xenc.training_pairs())   # NO_ROLE=1: read task only (ablation of the role task)
    B = RD.data(seed)
    rng.shuffle(A)
    if tseed != seed: rng.shuffle(B)
    sa, sb = len(A) // bs_role, read_epochs * (len(B) // bs_read)
    order = ["role"] * sa + ["read"] * sb
    P = pair_sites(B, seed) if pair_w > 0 else []    # PAIR_W=0 (default) is the recipe of joint_G10
    if P:
        order += ["pair"] * (sb // 4)
        print(f"pair sites {len(P)} ({sb // 4} steps of {bs_pair} pairs), weight {pair_w}, margin {margin}", flush=True)
    scl_w, scl_t, bs_scl = float(os.environ.get("SCL_W", "0")), float(os.environ.get("SCL_T", "0.3")), 16
    S = scl_sites(B, seed) if scl_w > 0 else []      # SCL_W=0 (default) is the recipe of joint_G10
    if S:
        order += ["scl"] * (sb // 3)
        print(f"contrastive sites {len(S)} ({sb // 3} steps of {bs_scl} sites, two dropout views), weight {scl_w}, temperature {scl_t}", flush=True)
    rng.shuffle(order)
    print(f"role pairs {len(A)} ({sa} steps), read pairs {len(B)} ({sb} steps)", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    net = Net().to(DEV)
    if LLRD < 1:                                     # lower layers learn more slowly: rate x LLRD per layer below the top
        L = net.enc.config.num_hidden_layers; groups = {}
        for n, p_ in net.named_parameters():
            m = re.search(r"enc\.(?:encoder\.)?layers?\.(\d+)\.", n)
            d = L - 1 - int(m.group(1)) if m else (L if n.startswith("enc.embeddings") else 0)
            groups.setdefault(d, []).append(p_)
        pg = [dict(params=v, lr=lr * LLRD ** d) for d, v in sorted(groups.items())]
        opt = torch.optim.AdamW(pg, lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in pg], total_steps=len(order), pct_start=0.06, anneal_strategy="linear")
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=len(order), pct_start=0.06, anneal_strategy="linear")
    net.train()
    ia = ib = 0
    micro = int(os.environ.get("JOINT_MICRO", "0"))
    tot = {"role": [0.0, 0], "read": [0.0, 0], "pair": [0.0, 0], "scl": [0.0, 0], "scl_ce": [0.0, 0]}
    for step, task in enumerate(order, 1):
        if task == "role":
            b = A[ia:ia + bs_role]; ia += bs_role
            enc = tok([with_tail(x[0], rng, q_tail) for x in b], [x[1] for x in b], truncation=True, max_length=xenc.MAX_LEN, padding=True, return_tensors="pt").to(DEV)
            y = torch.tensor(np.stack([x[2] for x in b]), device=DEV)
            v = torch.tensor(np.stack([x[3] for x in b]), device=DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net("role", **enc)
            loss = nn.functional.binary_cross_entropy_with_logits(lg.float(), y, reduction="none")
            loss = (loss * v).sum() / v.sum().clamp(min=1)
        elif task == "scl":
            # 16 sites, each with an open question, one naming a reading and one that does not concern the site
            # (hard negatives on the same site); every row is encoded twice with different dropout (two views).
            rows = []
            for t, o, n, z in rng.sample(S, bs_scl):
                rows += [(rng.choice(o), t, 2), (rng.choice(n), t, 1)] + ([(rng.choice(z), t, 0)] if z else [])
            rows = rows * 2
            enc = tok([q for q, _, _ in rows], [t for _, t, _ in rows], truncation=True, max_length=READ_LEN, padding=True, return_tensors="pt").to(DEV)
            y = torch.tensor([c for _, _, c in rows], device=DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, x = net("scl", **enc)
            ce = nn.functional.cross_entropy(lg.float(), y)
            con = supcon(x, y, scl_t)
            loss = ce + scl_w * con
            tot["scl_ce"][0] += ce.item(); tot["scl_ce"][1] += 1
            tot["scl"][0] += con.item() - loss.item()      # the line below adds loss.item(): keeps the contrastive part only
        elif task == "pair":
            # same site, an open question and one that names a reading: the open score must be higher by a margin
            b = [(t, rng.choice(o), rng.choice(n)) for t, o, n in rng.sample(P, bs_pair)]
            enc = tok([q for _, q, _ in b] + [q for _, _, q in b], [t for t, _, _ in b] * 2, truncation=True, max_length=READ_LEN, padding=True, return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net("read", **enc).float()
            s = lg[:, 2] - torch.logsumexp(lg[:, :2], -1)          # log-odds of "open"
            loss = pair_w * torch.relu(margin - (s[:bs_pair] - s[bs_pair:])).mean()
        else:
            if ib + bs_read > len(B):
                rng.shuffle(B); ib = 0
            b = B[ib:ib + bs_read]; ib += bs_read
            enc = enc_read(tok, [with_tail(q, rng, q_tail) for q, _, _ in b], [t for _, t, _ in b])
            yb = torch.tensor([y for _, _, y in b], device=DEV)
            if micro:                                  # JOINT_MICRO=n: the same batch in chunks of n, gradients summed (same update, less memory)
                opt.zero_grad(); loss = 0.0
                for i in range(0, len(b), micro):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = net.read_logits({k: v[i:i + micro] for k, v in enc.items()})
                    li = read_loss(lg.float(), yb[i:i + micro]) * len(yb[i:i + micro]) / len(b)      # a mean per chunk, weighted by its size
                    li.backward(); loss = loss + li.detach()
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = net.read_logits(enc).float()
                    lg2 = net.read_logits(enc).float() if RDROP > 0 else None
                loss = read_loss(lg, yb)
                if RDROP > 0:                          # the same batch twice with different dropout: both fit the labels and agree
                    a_, b_ = torch.log_softmax(lg, -1), torch.log_softmax(lg2, -1)
                    kl = (nn.functional.kl_div(a_, b_, log_target=True, reduction="batchmean") + nn.functional.kl_div(b_, a_, log_target=True, reduction="batchmean")) / 2
                    loss = (loss + read_loss(lg2, yb)) / 2 + RDROP * kl
        if not (micro and task == "read"):
            opt.zero_grad(); loss.backward()
        if FGM > 0 and task == "read":                 # one more pass with the embeddings moved along their gradient
            emb = net.enc.get_input_embeddings().weight
            r_ = FGM * emb.grad / (emb.grad.norm() + 1e-12); emb.data.add_(r_)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                la = read_loss(net.read_logits(enc).float(), yb)
            la.backward(); emb.data.sub_(r_)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        tot[task][0] += loss.item(); tot[task][1] += 1
        if step % 2000 == 0:
            print(f"step {step}/{len(order)} " + " ".join(f"{k} {v[0] / max(v[1], 1):.4f}" for k, v in tot.items()), flush=True)
            tot = {"role": [0.0, 0], "read": [0.0, 0], "pair": [0.0, 0], "scl": [0.0, 0], "scl_ce": [0.0, 0]}
    torch.save(net.state_dict(), path(seed))


_NET = {}


def load(seed: int):
    if seed not in _NET:
        net = Net().to(DEV)
        net.load_state_dict(torch.load(path(seed), map_location=DEV))
        _NET[seed] = (net.eval(), AutoTokenizer.from_pretrained(MODEL))
    return _NET[seed]


@torch.no_grad()
def read_pairs(items: list[tuple[str, str]], seed: int) -> np.ndarray:
    """P(none, named, open) for (question, group or trigger text) pairs."""
    net, tok = load(seed)
    order = np.argsort([len(q) + len(t) for q, t in items])
    out = np.zeros((len(items), 3), dtype=np.float32)
    for i in range(0, len(items), 256):
        idx = order[i:i + 256]
        enc = enc_read(tok, [items[j][0] for j in idx], [items[j][1] for j in idx])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[idx] = torch.softmax(net.read_logits(enc).float(), -1).cpu().numpy()
    return out


@functools.lru_cache(maxsize=64)
def _schema(name: str):
    """The schema items of a database, built once (it reads the SQLite file: 2 s for a BIRD database, which was paid for every
    question until 2026-12-09)."""
    import xenc
    return xenc.Schema(name)


@torch.no_grad()
def role_scores(name: str, questions: list[str], seed: int) -> np.ndarray:
    """Logits [question, atom] for the canonical atoms of a database (same layout as xenc.score)."""
    import xenc
    net, tok = load(seed)
    sch = _schema(name)
    out = np.full((len(questions), len(sch.atoms)), -20.0, dtype=np.float32)
    pairs = [(qi, ii) for qi in range(len(questions)) for ii in range(len(sch.items))]
    for s in range(0, len(pairs), 256):
        b = pairs[s:s + 256]
        enc = tok([questions[q] for q, _ in b], [sch.text[sch.items[i]] for _, i in b], truncation=True,
                  max_length=xenc.MAX_LEN, padding=True, return_tensors="pt").to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = net("role", **enc).float().cpu().numpy()
        for (q, i), row in zip(b, lg):
            ok = sch.valid[i]
            out[q, sch.atom_at[i][ok]] = row[ok]
    return out


if __name__ == "__main__":
    train(int(sys.argv[2]), lr=float(os.environ.get("JOINT_LR", "2e-5")), bs_role=int(os.environ.get("JOINT_BS_ROLE", "48")), bs_read=int(os.environ.get("JOINT_BS_READ", "32")))
