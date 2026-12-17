"""Development-set score of one checkpoint, for comparing model variants (never the test sets).
    JOINT_TAG=<tag> [JOINT_MODEL=..] [variant env] python dev_eval.py score    # GPU: features, then .cache/dev_<tag>.json
    python dev_eval.py table                                                   # every scored tag
Sets: AmbiQT dev (1,439 questions, 302 ambiguous), AMBROSIA few-shot vague (162, 41) and scope / attachment (few-shot split).
Fixed rule at 0.5; AUROC of the question score is threshold-free."""
import glob, json, os, sys
import numpy as np
from vector_index import CACHE


def score():
    import precise_compare as PC, curve as C
    A, D, DE, EK = PC.A, PC.D, PC.DE, PC.EK
    rows = A.test_rows(types=("scope", "attachment"), split="few_shot_examples")
    F = EK.cached("scope_att", lambda: EK.feats([(r["db"], r["question"]) for r in rows]))
    S = {"AmbiQT dev": [(bool(f["label"]), D.score(f, True)) for f in DE.feats("ambiqt-dev")],
         "vague": [(bool(f["label"]), D.score(f, True)) for f in DE.feats("ambrosia-dev")]}
    for t in ("scope", "attachment"):
        S[t] = [(bool(r["label"]), D.score(F[(r["db"], r["question"])], True)) for r in rows if r["ambig_type"] == t]
    S["pooled"] = [x for v in list(S.values()) for x in v]
    out = {}
    for k, v in S.items():
        y = np.array([a for a, _ in v]); z = np.array([b for _, b in v]); h = z >= .5; tp = (y & h).sum()
        out[k] = dict(n=len(v), amb=int(y.sum()), P=100 * tp / max(h.sum(), 1), R=100 * tp / max(y.sum(), 1), F1=200 * tp / max(h.sum() + y.sum(), 1), AUROC=100 * C.auroc(y, z))
    json.dump(out, open(CACHE / f"dev_{DE.TAG}.json", "w"), indent=1)
    print(DE.TAG, {k: round(v["F1"], 1) for k, v in out.items()})


def table():
    print(f"{'tag':10s} {'AmbiQT dev':>10s} {'vague':>6s} {'scope':>6s} {'attach':>6s} | pooled P     R    F1  AUROC")
    for p in sorted(glob.glob(str(CACHE / "dev_*.json"))):
        d = json.load(open(p))
        if "pooled" not in d: continue
        print(f"{os.path.basename(p)[4:-5]:10s} {d['AmbiQT dev']['F1']:10.1f} {d['vague']['F1']:6.1f} {d['scope']['F1']:6.1f} {d['attachment']['F1']:6.1f} |      {d['pooled']['P']:5.1f} {d['pooled']['R']:5.1f} {d['pooled']['F1']:5.1f}  {d['pooled']['AUROC']:5.1f}")


if __name__ == "__main__":
    {"score": score, "table": table}[sys.argv[1]]()
