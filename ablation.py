"""Ablations from stored features: what each part of the pipeline contributes.  (no GPU, no LLM)

    JOINT_TAG=<tag> python ablation.py
Rows: the full detector, then one part removed at a time.  F1 at the fixed rule 0.5 (precision / recall).
BIRD written: stored rule groups, with the data test (groups whose readings give the same result are dropped) unless stated.
"""
import os
import numpy as np
import ambiguity_score as S, curve as C, filter_eval as FE, precise_compare as PC, triggers as TR

SETS = ["AMBROSIA test", "attachment", "scope", "vague", "ambiqt-heldout", "ambiqt-tables", "BIRD written"]
SHOW = {"AMBROSIA test": "AMBROSIA all", "attachment": "condition after A and B", "scope": "each or all", "vague": "one word, several columns",
        "ambiqt-heldout": "AmbiQT held-out", "ambiqt-tables": "AmbiQT tables", "BIRD written": "BIRD written"}


def score(f, words=True, rules=True, gate=True, both_ways=True):
    out = [0.0]
    if words:
        out += [min(s["open"], s["strength"]) if gate else s["open"] for s in C.all_groups(f)]
    if rules:
        out += [t["open"] for t in (TR.current(f) if both_ways else f["triggers"])]
    return max(out)


def f1(y, h):
    tp = (y & h).sum(); p = tp / max(h.sum(), 1); r = tp / max(y.sum(), 1)
    return f"{200 * p * r / max(p + r, 1e-9):5.1f} ({100 * p:3.0f}/{100 * r:3.0f})"


def main():
    ST = {k.strip(): v for k, v in S.sets().items()}
    import bird_eval as BE, pickle
    Fb = pickle.load(open(FE.CACHE / f"bird_feats_{PC.DE.TAG}.pkl", "rb"))
    raw = [(bool(r["label"]), Fb[r["db"], r["q"]], None) for r in BE.rows() if r["src"] == "written"]
    rows = [("full detector", {}, False), ("without word groups (rules only)", dict(words=False), False), ("without rule groups (word groups only)", dict(rules=False), False),
            ("without the offline strength of word groups", dict(gate=False), False), ("without the many-to-many data condition", dict(both_ways=False), False),
            ("without the data test on probe queries (BIRD)", {}, True)]
    print(f"checkpoint {PC.DE.TAG}\n{'':48s}" + "".join(f"{SHOW[s]:>27s}" for s in SETS))
    for name, kw, nocut in rows:
        line = f"{name:48s}"
        for s in SETS:
            R = raw if (s == "BIRD written" and nocut) else ST[s]; y = np.array([r[0] for r in R])
            line += f"{f1(y, np.array([score(r[1], **kw) >= .5 for r in R])):>27s}"
        print(line)


if __name__ == "__main__":
    main()
