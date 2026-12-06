"""Small check before any full training run: continue checkpoint G10 for a few steps with hard 'none' rows mixed in
(hard_none.py), then score BIRD again.  A control continues G10 for the same steps without them.

    CUDA_VISIBLE_DEVICES=<gpu> JOINT_TAG=G READ_EXTRA=.cache/trigpairs_bal5.json READ_EXTRA_X=1 python hard_pilot.py V 8    # 8 hard rows per batch of 32
    CUDA_VISIBLE_DEVICES=<gpu> JOINT_TAG=G READ_EXTRA=.cache/trigpairs_bal5.json READ_EXTRA_X=1 python hard_pilot.py W 0    # control
    ... python hard_pilot.py X 8 1500 hard_gen.json      # written cue-word rows (hard_gen.py); several files: a.json,b.json
Writes .cache/joint_<tag>10.pt and .cache/bird_feats_<tag>10.pkl; report with BIRD_FEATS=bird_feats_<tag>10.pkl python bird_eval.py report
"""
import json, os, pickle, random, sys, time
import numpy as np
import torch
import torch.nn as nn

tag, n_hard = sys.argv[1], int(sys.argv[2]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
import joint as J, group_read as RD, xenc
from vector_index import CACHE

t0 = time.time(); rng = random.Random(10); torch.manual_seed(10)
A = list(xenc.training_pairs()); B = RD.data(10); H = [tuple(x) for f in (sys.argv[4].split(",") if len(sys.argv) > 4 else ["hard_none.json"]) for x in json.load(open(CACHE / f))[:4000]]   # argv[4]: files of hard rows
rng.shuffle(A); rng.shuffle(B); rng.shuffle(H)
net, tok = J.load(10); net.train()                                    # checkpoint G10 (JOINT_TAG=G)
opt = torch.optim.AdamW(net.parameters(), lr=5e-6, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, total_iters=steps + steps // 2)
ia = ib = ih = 0; tot = [0.0, 0.0]
for step in range(1, steps + 1):
    for task in (["read", "role"] if step % 2 == 0 else ["read"]):   # one role step per two read steps keeps the role head in place
        if task == "role":
            b = A[ia:ia + 48]; ia += 48
            enc = tok([x[0] for x in b], [x[1] for x in b], truncation=True, max_length=xenc.MAX_LEN, padding=True, return_tensors="pt").to(J.DEV)
            y = torch.tensor(np.stack([x[2] for x in b]), device=J.DEV); v = torch.tensor(np.stack([x[3] for x in b]), device=J.DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net("role", **enc)
            loss = nn.functional.binary_cross_entropy_with_logits(lg.float(), y, reduction="none"); loss = (loss * v).sum() / v.sum().clamp(min=1)
        else:
            b = B[ib:ib + 32 - n_hard] + [H[(ih + j) % len(H)] for j in range(n_hard)]; ib += 32 - n_hard; ih += n_hard   # hard rows are cycled
            enc = tok([q for q, _, _ in b], [t for _, t, _ in b], truncation=True, max_length=128, padding=True, return_tensors="pt").to(J.DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net("read", **enc)
            loss = nn.functional.cross_entropy(lg.float(), torch.tensor([y for _, _, y in b], device=J.DEV))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        tot[task == "role"] += loss.item()
    if step % 250 == 0:
        print(f"step {step}/{steps} read {tot[0] / 250:.4f} role {tot[1] / 125:.4f}  {time.time() - t0:.0f}s", flush=True); tot = [0.0, 0.0]
net.eval(); torch.save(net.state_dict(), CACHE / f"joint_{tag}10.pt")
print(f"trained in {time.time() - t0:.0f}s (read rows used: {ib} regular, {ih} hard)", flush=True)

import bird_eval as BE, detector as D                                # the model in J._NET[10] is now the continued one
R = BE.rows(); F = {}
for db in sorted({r["db"] for r in R}):
    qs = sorted({r["q"] for r in R if r["db"] == db}); d = D.Detector(db)
    for q, f in zip(qs, d.features(qs)):
        F[db, q] = f
    print(db, len(qs), f"{time.time() - t0:.0f}s", flush=True)
pickle.dump(F, open(CACHE / f"bird_feats_{tag}10.pkl", "wb"))
