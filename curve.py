"""Threshold-free comparison with the baselines: AUROC, average precision, and precision at matched recall.

Our score for a question is max over groups of min(open, normalised strength) (the two quantities the
main rule thresholds at 0.5).  Baselines keep their own scores (direct GPT answer is binary: one point).
Usage: python curve.py
"""
import json, numpy as np
import unified as U
from vector_index import CACHE

SPLIT = json.load(open("ambrosia_split.json"))
BL = {"GPT-5.4 direct": "direct_gpt-5.4", "GPT-5.4 interpretations": "interpret_gpt-5.4", "IntentRL-4B": "intentrl_IntentRL-4B"}
BLSPLIT = {"ambiqt-heldout": "heldout", "ambiqt-tables": "tables", "ambrosia-test": "ambrosia"}


def our_score(f):
    return max([min(d["open"], d["strength"]) for d in all_groups(f)], default=0.0)


def all_groups(f):
    out = []
    for g in f["groups"]:
        r = U.relevance(g)
        s = min(1.0, (g["s1"] + g["s3"]) / 2 / f["top"])
        h = U.entropy(np.array(g["e"]), np.array(g["xm"]), U.TAU)
        out.append(dict(open=(g["po"] + min(r, h)) / 2, strength=s))
    return out


def auroc(y, s):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                   # average ranks of ties
        m = s == v; r[m] = r[m].mean()
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def points(y, s):
    """(threshold, precision, recall) for every distinct threshold, high to low."""
    out = []
    for t in sorted(np.unique(s), reverse=True):
        p = s >= t; tp = (y & p).sum()
        out.append((float(t), tp / max(p.sum(), 1), tp / y.sum()))
    return out


def ap(y, s):
    pts = points(y, s); a = 0.0; pr = 0.0
    for _, p, r in pts:
        a += p * (r - pr); pr = r
    return float(a)


def at(y, s, t):
    p = s >= t; tp = (y & p).sum()
    return 100 * (p == y).mean(), 200 * tp / max(p.sum() + y.sum(), 1), 100 * tp / max(p.sum(), 1), 100 * tp / y.sum()


def prec_at_recall(y, s, rec):
    c = [p for _, p, r in points(y, s) if r >= rec - 1e-9]
    return 100 * max(c) if c else float("nan")


def main():
    for split in ("ambiqt-heldout", "ambiqt-tables", "ambrosia-test"):
        F = U.features(split); U.add_database_scale(F); U.add_reading(F)
        subsets = [("all", None)] if split != "ambrosia-test" else [("build", set(SPLIT["build"])), ("final", set(SPLIT["final"]))]
        for name, dbs in subsets:
            Fs = [f for f in F if dbs is None or f["db"] in dbs]
            y = np.array([bool(f["label"]) for f in Fs]); s = np.array([our_score(f) for f in Fs])
            print(f"\n== {split} / {name}: {len(y)} questions, {100 * y.mean():.0f}% ambiguous")
            print(f"  ours            AUROC {100 * auroc(y, s):.1f}  AP {100 * ap(y, s):.1f}  | " +
                  "  ".join("t=%.1f acc %.1f F1 %.1f P%.0f R%.0f" % ((t,) + at(y, s, t)) for t in (0.5, 0.4, 0.3)))
            for label, tag in BL.items():
                rows = json.load(open(CACHE / f"bl_rows_{tag}_{BLSPLIT[split]}.json"))
                rows = [r for r in rows if dbs is None or r["db"] in dbs]
                yb = np.array([bool(r["label"]) for r in rows]); sb = np.array([float(r["score"]) for r in rows])
                line = f"  {label:24s} AUROC {100 * auroc(yb, sb):.1f}  AP {100 * ap(yb, sb):.1f}  | "
                for t, p, r in points(yb, sb):
                    if 0 < r < 1 or len(np.unique(sb)) <= 2:
                        if t <= sb.min(): continue
                        line += f"[s>={t:g}: P{100 * p:.0f} R{100 * r:.0f} | ours P at same R: {prec_at_recall(y, s, r):.0f}] "
                print(line)


if __name__ == "__main__":
    main()
