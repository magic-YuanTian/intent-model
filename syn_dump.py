"""Intent-model outputs for each database's own synthetic questions (offline, no benchmark data).

either_both.gen wrote, for every exclusive group of a database, example questions of three kinds:
"either" (vague: ambiguous by construction), "only" and "both" (precise). Running the online
scorer on them gives every database a small labelled set of its own, used to calibrate the
ambiguity score per database (syn_calib.py). Nothing here touches a benchmark question or label.

    python syn_dump.py <shard> <n_shards>        # writes .cache/syn_dump_<shard>of<n>.pkl
"""
from __future__ import annotations

import pickle
import random
import sys

import numpy as np

import either_both as EB
import hybrid
import structure
from final import calibrator, with_xenc
from predict import CATALOGUES
from stack import features

_orig = structure.embed_tagged
hybrid.embed_tagged = lambda tag, texts: _orig("syn_" + tag[5:] if tag.startswith("gold_") else tag, texts)

PER_KIND = {"either": 2, "only": 2, "both": 1}


def pick(name: str, rng: random.Random) -> list[dict]:
    out = []
    for g in EB.gen(name):
        if len(g.get("members", [])) < 2:
            continue
        pools = {"either": [str(q) for q in g.get("either", [])],
                 "only": [str(q) for v in g["only"].values() for q in v[:1]],
                 "both": [str(q) for q in g.get("both", [])]}
        for kind, k in PER_KIND.items():
            qs = [q for q in pools[kind] if q.strip()]
            for q in rng.sample(qs, min(k, len(qs))):
                out.append(dict(db=name, q=q, kind=kind, label=kind == "either", group="|".join(sorted(g["members"]))))
    seen, uniq = set(), []
    for r in out:
        if r["q"] not in seen:
            seen.add(r["q"]); uniq.append(r)
    return uniq


def main(shard: int, n: int):
    names = {}
    for which, cat in (("fewshot", "styled"), ("test", "styled"), ("ambiqt-dev", "full"),
                       ("ambiqt-heldout", "full"), ("ambiqt-tables", "full")):
        for x in EB.group(which):
            names[x] = cat
    todo = sorted(names)[shard::n]
    rng = random.Random(0)
    cals, rows = {}, []
    for name in todo:
        cat = names[name]
        sel = pick(name, random.Random(name))
        if not sel:
            continue
        if cat not in cals:
            nets, cal = calibrator(cat, use_xenc=True)
            cals[cat] = (nets, cal)
        nets, cal = cals[cat]
        try:
            d = with_xenc(hybrid.load(name, CATALOGUES[cat], canon=True, questions=[(r["q"], "") for r in sel]))
        except Exception as e:
            print("failed", name, type(e).__name__, e, flush=True)
            continue
        P = np.mean([c(features(d, nets)) for c in cal], 0)
        atoms = [tuple(a) for a in d["atoms"]]
        for i, r in enumerate(sel):
            rows.append(dict(r, P=P[i:i + 1], X=d["X"][i:i + 1], atoms=atoms))
        print(name, len(sel), flush=True)
        pickle.dump(rows, open(structure.CACHE / f"syn_dump_{shard}of{n}.pkl", "wb"), protocol=4)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
