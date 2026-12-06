"""Group relevance from the whole intent space, by nearest neighbours.

The intent predictor was fitted on catalogue questions that each name one specific column, so a
question using a broader word ("the chef") gets a low probability for every member of its group.
Here the space also holds the group intents: each database's index contains
  - the either / only / both example questions of every exclusive group  (relevant to that group)
  - catalogue questions, relevant to a group when their base intents involve one of its members
and the relevance of group g to a question is the similarity-weighted share of its K nearest
index entries that are relevant to g.

Adds 'rk' to every group in .cache/unified_feats_all.pkl.
"""
from __future__ import annotations

import json
import pickle
import random

import numpy as np

import either_both as EB
from vector_index import CACHE, embed

K, TAU, N_CAT = 10, 0.05, 400


def catalogue(name: str) -> list[dict]:
    out = []
    for tag in ("catalogue3", "catalogue4a", "catalogue4b"):
        p = CACHE / f"{tag}_{name}.json"
        if p.exists():
            out += json.load(open(p))
    seen, uniq = set(), []
    for c in out:
        if c["question"] not in seen:
            seen.add(c["question"]); uniq.append(c)
    return random.Random(0).sample(uniq, min(N_CAT, len(uniq)))


def touches(atoms, members) -> bool:
    ms = set(members)
    return any(isinstance(x, str) and (x in ms or x.split(".")[0] in ms)
               for a in atoms if a[0] != "join" for x in a[1:])


def main():
    F, Y = pickle.load(open(CACHE / "unified_feats_all.pkl", "rb"))
    for split, feats in F.items():
        dbs = sorted({f["db"] for f in feats})
        index = {}
        for n in dbs:
            gs = EB.gen(n)
            entries = []                                       # (text, example-of-group or None, atoms)
            for gi, g in enumerate(gs):
                for q in g["either"] + g["both"] + [x for v in g["only"].values() for x in v]:
                    if str(q).strip():
                        entries.append((str(q), tuple(sorted(g["members"])), None))
            for c in catalogue(n):
                entries.append((c["question"], None, c["atoms"]))
            index[n] = entries
        texts = sorted({e[0] for es in index.values() for e in es} | {f["q"] for f in feats})
        E = embed(texts)
        E = E / np.linalg.norm(E, axis=1, keepdims=True)
        ix = {t: i for i, t in enumerate(texts)}
        mats = {n: E[[ix[e[0]] for e in es]] for n, es in index.items()}
        for f in feats:
            es = index[f["db"]]
            s = mats[f["db"]] @ E[ix[f["q"]]]
            keep = np.array([e[0] != f["q"] for e in es])      # never match a question to itself
            s = np.where(keep, s, -1)
            top = np.argsort(-s)[:K]
            w = np.exp((s[top] - s[top].max()) / TAU)
            for g in f["groups"]:
                key = tuple(sorted(g["members"]))
                rel = np.array([es[i][1] == key if es[i][1] is not None else touches(es[i][2], g["members"]) for i in top], float)
                g["rk"] = float((w * rel).sum() / w.sum())
        print(split, "done", flush=True)
    pickle.dump((F, Y), open(CACHE / "unified_feats_all.pkl", "wb"))


if __name__ == "__main__":
    main()
