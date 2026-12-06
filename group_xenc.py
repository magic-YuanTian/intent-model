"""Cross-encoder relevance of a whole exclusive group (zero-shot).

The cross-encoder was trained on (question, one schema item). A question that uses a broader word
("the chef") matches neither member strongly. Here the group itself is an item: its text lists the
members the way merged look-alike columns are listed in training ("... | same as ..."), so the
model reads the question against the notion as a whole. Output: max role logit per (question, group),
stored as 'xg' in the unified features.

    CUDA_VISIBLE_DEVICES=2 python group_xenc.py
"""
from __future__ import annotations

import pickle

import numpy as np
import torch
from transformers import AutoTokenizer

import structure
import unified as U
import xenc
from base_intents import load_database


def group_text(db, members: list[str]) -> str:
    if all(m in db.columns for m in members):
        c = db.columns[members[0]]
        vals = ", ".join(str(v)[:25] for m in members for v in db.columns[m].samples[:2])
        return (f"table {c.table} | column {c.name} ({c.type or 'text'}) | values: {vals}"
                f" | same as {', '.join(members[1:])}")
    cols = [c.name for m in members for c in db.columns.values() if c.table == m][:14]
    return f"table {members[0]} | one row per {' or '.join(members)} | columns: {', '.join(cols)} | same as {', '.join(members[1:])}"


@torch.no_grad()
def main():
    net = xenc.XEnc().to(xenc.DEV)
    net.load_state_dict(torch.load(structure.CACHE / "xenc.pt"))
    net.eval()
    tok = AutoTokenizer.from_pretrained(xenc.MODEL)
    for split in U.SPLITS:
        path = structure.CACHE / f"unified2_feats_{split}.pkl"
        F = pickle.load(open(path, "rb"))
        dbs, pairs, where = {}, [], []
        for f in F:
            if f["db"] not in dbs:
                dbs[f["db"]] = load_database(f["db"])
            for g in f["groups"]:
                pairs.append((f["q"], group_text(dbs[f["db"]], g["members"])))
                where.append(g)
        for s in range(0, len(pairs), 256):
            b = pairs[s:s + 256]
            enc = tok([q for q, _ in b], [t for _, t in b], truncation=True, max_length=xenc.MAX_LEN,
                      padding=True, return_tensors="pt").to(xenc.DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(**enc).float().cpu().numpy()
            for g, row in zip(where[s:s + 256], lg):
                g["xg"] = float(row.max())
        pickle.dump(F, open(path, "wb"))
        print(split, len(pairs), "pairs", flush=True)


if __name__ == "__main__":
    main()
