"""Held-out evaluation on all Spider dev databases.

Everything that is learned across databases (structure probe, calibrator) is trained on Spider
TRAIN databases only. Each dev database contributes only its schema, its stored data and its
LLM-written catalogue; its gold questions are used for scoring only.

    python final.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

import structure
import structure_mlp
from hybrid import load, s_ridge
from pipeline import auroc
from predict import CATALOGUES, predict_sets, slot_index
from stack import binary_entropy, features, fit


def ok(n: str, cat: str = "styled") -> bool:
    """The database has its catalogue already (evaluation never triggers generation)."""
    tags = ("catalogue3", "catalogue4a", "catalogue4b") if cat == "full" else ("catalogue3",)
    return all((structure.CACHE / f"{t}_{n}.json").exists() for t in tags)


def structure_model(cat: str):
    if cat == "full":
        import structure_v3
        return structure_v3.model(cat)
    return structure_mlp.model()


def with_xenc(d: dict) -> dict:
    """Attach cross-encoder logits for the gold questions of this database."""
    import xenc
    d["X"] = xenc.score(d["db"].name, [q for q, _ in d["gold"]])
    assert d["X"].shape == d["G"].shape
    return d


def calibrator(cat="styled", lam=0.3, use_xenc=False):
    """Structure nets and calibrator ensemble, trained on the Spider TRAIN databases."""
    sp = json.load(open(structure.CACHE / "splits.json"))
    nets = structure_model(cat)
    prep = with_xenc if use_xenc else (lambda d: d)
    tr = [prep(load(n, CATALOGUES[cat], canon=True)) for n in sp["train"] if ok(n, cat)]
    ftr = [features(d, nets, lam) for d in tr]
    X = np.concatenate([f[d["G"].any(1)].reshape(-1, f.shape[-1]) for f, d in zip(ftr, tr)])
    y = np.concatenate([d["G"][d["G"].any(1)].reshape(-1) for d in tr])
    return nets, [fit(X, y, seed=s) for s in range(3)]


def run(cat="styled", lam=0.3, beta=0.2, out="final_rows.json", use_xenc=False):
    sp = json.load(open(structure.CACHE / "splits.json"))
    nets = structure_model(cat)
    prep = with_xenc if use_xenc else (lambda d: d)
    tr = [prep(load(n, CATALOGUES[cat], canon=True)) for n in sp["train"] if ok(n, cat)]
    ftr = [features(d, nets, lam) for d in tr]
    X = np.concatenate([f[d["G"].any(1)].reshape(-1, f.shape[-1]) for f, d in zip(ftr, tr)])
    y = np.concatenate([d["G"][d["G"].any(1)].reshape(-1) for d in tr])
    print(f"calibrator: {len(tr)} train databases, {sum(int(d['G'].any(1).sum()) for d in tr)} questions, "
          f"{len(y)} (question, atom) pairs, {y.mean():.2%} positive")
    cal = [fit(X, y, seed=s) for s in range(3)]
    rows = []
    print(f"{'database':30s} {'n':>4s} {'atoms':>6s} {'cat':>5s} {'simple':>7s} {'calib':>7s} {'oracle-struct':>13s}")
    for name in [n for n in sp["dev"] if ok(n, cat)]:
        d = prep(load(name, CATALOGUES[cat], canon=True))
        keep = np.flatnonzero(d["G"].any(1))
        slots = slot_index(d["atoms"])
        S = s_ridge(d, lam) + beta * d["V"]
        counts, _ = structure_mlp.predict(nets, d["Q"])
        true = np.stack([np.minimum(np.bincount(slots[g], minlength=len(structure.SLOTS)),
                                    structure.MAX_COUNT) for g in d["G"]])
        A = predict_sets(S, counts, slots)
        O = predict_sets(S, true, slots)
        P = np.mean([c(features(d, nets, lam)) for c in cal], 0)
        B = P > 0.5
        G = d["G"]
        H = binary_entropy(P).sum(1)
        logp = np.log(np.maximum(P, 1 - P)).sum(1)
        for i in keep:
            rows.append(dict(db=name, q=d["gold"][i][0], sql=d["gold"][i][1],
                             simple=bool((A[i] == G[i]).all()), calib=bool((B[i] == G[i]).all()),
                             oracle=bool((O[i] == G[i]).all()),
                             tp=int((B[i] & G[i]).sum()), fp=int((B[i] & ~G[i]).sum()), fn=int((~B[i] & G[i]).sum()),
                             H=float(H[i]), logp=float(logp[i]), n_gold=int(G[i].sum()),
                             pred=[d["atoms"][j] for j in np.flatnonzero(B[i])],
                             gold=[d["atoms"][j] for j in np.flatnonzero(G[i])],
                             unsure=sorted(((float(P[i, j]), d["atoms"][j]) for j in range(P.shape[1])
                                            if 0.1 < P[i, j] < 0.9), reverse=True)))
        sub = rows[-len(keep):]
        f = lambda k: np.mean([r[k] for r in sub])
        print(f"{name:30s} {len(keep):4d} {len(d['atoms']):6d} {len(d['cat']):5d} {f('simple'):7.1%} {f('calib'):7.1%} {f('oracle'):13.1%}")
    f = lambda k: np.mean([r[k] for r in rows])
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    p, r = tp / (tp + fp), tp / (tp + fn)
    wrong = [not r_["calib"] for r_ in rows]
    print(f"\nALL n={len(rows)}  simple {f('simple'):.1%}  calibrated {f('calib'):.1%}  with true structure {f('oracle'):.1%}")
    print(f"calibrated atoms: P {p:.1%}  R {r:.1%}  F1 {2 * p * r / (p + r):.1%}")
    print(f"AUROC, is the predicted intent wrong?  entropy {auroc([r_['H'] for r_ in rows], wrong):.3f}   "
          f"-log p(predicted set) {auroc([-r_['logp'] for r_ in rows], wrong):.3f}")
    order = np.argsort([r_["H"] for r_ in rows])
    for frac in (0.25, 0.5, 0.75):
        k = int(len(rows) * frac)
        print(f"  the {frac:.0%} lowest-entropy questions: exact {np.mean([rows[i]['calib'] for i in order[:k]]):.1%}")
    json.dump(rows, open(structure.CACHE / out, "w"), indent=1)
    return rows


if __name__ == "__main__":
    run()
