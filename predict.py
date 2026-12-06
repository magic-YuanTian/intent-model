"""Full embedding-only prediction of the intent (a set of canonical atoms) and its evaluation.

    per-database probe   : question embedding -> score of every atom   (trained on the catalogue)
    value evidence       : a stored value appears in the question -> bonus for filter(column)
    structure probe      : question embedding -> how many atoms of each kind (trained on Spider train)
    prediction           : for each kind, the top-n atoms of that kind

    python predict.py concert_singer pets_1 car_1 world_1 flight_2
"""
from __future__ import annotations

import sys

import numpy as np

import expand
import structure
import structure_mlp
import styled
from hybrid import load, s_ridge

CATALOGUES = {
    "template": lambda n: [c for c in expand.expand(n) if c.get("source") == "template"],
    "template+atom": expand.expand,
    "styled": styled.build,
    "all": lambda n: expand.expand(n) + styled.build(n),
    "styled+swap": lambda n: _swap(styled.build(n), n),
}


def _swap(cat, name, k=2):
    from augment import augment
    from base_intents import load_database
    return cat + augment(cat, load_database(name), k)


styled.build.tag = "styled"
styled.full.tag = "full"
CATALOGUES["full"] = styled.full


def slot_index(atoms) -> np.ndarray:
    return np.array([structure.SLOTS.index(structure.slot_of(a)) for a in atoms])


def predict_sets(S: np.ndarray, counts: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """Boolean [q, atom]: per slot, the top-n atoms."""
    P = np.zeros(S.shape, dtype=bool)
    for i in range(len(S)):
        for j, n in enumerate(counts[i]):
            idx = np.flatnonzero(slots == j)
            if n and len(idx):
                P[i, idx[np.argsort(-S[i, idx])[:n]]] = True
    return P


def evaluate(names, cat="all", lam=0.3, beta=0.2, verbose=True):
    nets = structure_mlp.model()
    tot = dict(n=0, exact=0, exact_oracle=0, struct=0, tp=0, fp=0, fn=0)
    for name in names:
        d = load(name, CATALOGUES[cat], canon=True)
        slots = slot_index(d["atoms"])
        S = s_ridge(d, lam) + beta * d["V"]
        counts, _ = structure_mlp.predict(nets, d["Q"])
        true = np.stack([np.minimum(np.bincount(slots[g], minlength=len(structure.SLOTS)),
                                    structure.MAX_COUNT) for g in d["G"]])
        keep = d["G"].any(1)
        P, PO = predict_sets(S, counts, slots), predict_sets(S, true, slots)
        G = d["G"]
        tot["n"] += keep.sum()
        tot["exact"] += (P == G).all(1)[keep].sum()
        tot["exact_oracle"] += (PO == G).all(1)[keep].sum()
        tot["struct"] += (counts == true).all(1)[keep].sum()
        tot["tp"] += (P & G)[keep].sum(); tot["fp"] += (P & ~G)[keep].sum(); tot["fn"] += (~P & G)[keep].sum()
    n = tot["n"]
    p, r = tot["tp"] / (tot["tp"] + tot["fp"]), tot["tp"] / (tot["tp"] + tot["fn"])
    if verbose:
        print(f"{cat:14s} lam={lam:<4g} beta={beta:<4g} n={n}  exact {tot['exact'] / n:.1%}   "
              f"exact with true structure {tot['exact_oracle'] / n:.1%}   structure right {tot['struct'] / n:.1%}   "
              f"atom P {p:.1%} R {r:.1%} F1 {2 * p * r / (p + r):.1%}")
    return tot


if __name__ == "__main__":
    names = sys.argv[1:]
    for cat in ("styled", "styled+swap"):
        evaluate(names, cat)
