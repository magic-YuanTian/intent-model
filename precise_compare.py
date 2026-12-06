"""Our detector on the split PRECISE-LLM reports as held-out: AMBROSIA few_shot_examples, 128 ambiguous / 295 clear.
Question-level flag, fixed rule 0.5, checkpoint from JOINT_TAG.  Reads cached features only (no GPU, no LLM).
Caveats printed with the table.   python precise_compare.py
"""
import collections
import numpy as np
import filter_eval as FE

A, D, DE, EK = FE.A, FE.D, FE.DE, FE.EK
PRECISE = dict(P=0.629, R=0.688, F1=0.657)                      # held-out numbers of the preprint; per-type recall and FPR are on its full set
PRECISE_FULL = dict(P=0.627, R=0.731, F1=0.675, FPR=0.187, attachment=0.844, scope=0.918, vague=0.408)


def rows(bad):
    out = []
    F = EK.cached("scope_att", lambda: None)
    for r in A.test_rows(types=("scope", "attachment"), split="few_shot_examples"):
        out.append((r["ambig_type"], bool(r["label"]), D.score(FE.cut(F[(r["db"], r["question"])], r["db"], bad), True)))
    for f in DE.feats("ambrosia-dev"):
        out.append(("vague", bool(f["label"]), D.score(FE.cut(f, f["db"], bad), True)))
    return out


def stats(rs):
    y = np.array([r[1] for r in rs]); z = np.array([r[2] >= .5 for r in rs]); tp, fp, fn, tn = (z & y).sum(), (z & ~y).sum(), (~z & y).sum(), (~z & ~y).sum()
    return dict(amb=int(y.sum()), clear=int((~y).sum()), P=tp / max(tp + fp, 1), R=tp / max(tp + fn, 1), F1=2 * tp / max(2 * tp + fp + fn, 1), FPR=fp / max(fp + tn, 1))


def test_feats():
    """Scope and attachment questions of the AMBROSIA test split, scored by the detector (rule groups; GPU on first call)."""
    def run():
        by = collections.defaultdict(list); out = {}
        for r in A.test_rows(types=("scope", "attachment"), split="test"):
            by[r["db"]].append(r["question"])
        for i, (db, qs) in enumerate(sorted(by.items())):
            qs = list(dict.fromkeys(qs))
            try:
                out.update({(db, q): f for q, f in zip(qs, D.Detector(db).features(qs))})
            except Exception as e:
                print(db, "failed", type(e).__name__, str(e)[:80], flush=True)
            if i % 50 == 0:
                print(i, len(by), flush=True)
        return out
    return EK.cached("scope_att_test", run)


def full():
    F = test_feats(); sp = __import__("json").load(open("ambrosia_split.json"))
    for name, bad in (("all groups", ()), ("probe test: drop same", ("same",))):
        R = [(r["ambig_type"], bool(r["label"]), D.score(FE.cut(F[(r["db"], r["question"])], r["db"], bad), True))
             for r in A.test_rows(types=("scope", "attachment"), split="test") if (r["db"], r["question"]) in F]
        V = DE.feats("ambrosia-test")
        R += [("vague", bool(f["label"]), D.score(FE.cut(f, f["db"], bad), True)) for f in V]
        H = [("vague", bool(f["label"]), D.score(FE.cut(f, f["db"], bad), True)) for f in V if f["db"] in set(sp["final"])]
        print(name)
        for t in ("attachment", "scope", "vague", "all"):
            s = stats([r for r in R if t in ("all", r[0])])
            print(f"   {t:11s} amb {s['amb']:4d} clear {s['clear']:4d} | P {s['P']:.3f} R {s['R']:.3f} F1 {s['F1']:.3f} | clear questions flagged {s['FPR']:.3f}")
        s = stats([r for r in R if r[0] != "vague"] + H)
        print(f"   {'all, vague untouched half only':s} amb {s['amb']:4d} clear {s['clear']:4d} | P {s['P']:.3f} R {s['R']:.3f} F1 {s['F1']:.3f} | clear questions flagged {s['FPR']:.3f}")
    print("PRECISE-LLM on the test split (thresholds set on it):", PRECISE_FULL)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["full"]:
        full(); sys.exit()
    for name, bad in (("all groups", ()), ("probe test: drop same", ("same",)), ("probe test: drop same and one empty", ("same", "different, one empty"))):
        R = rows(bad); print(name)
        for t in ("attachment", "scope", "vague", "all"):
            s = stats([r for r in R if t in ("all", r[0])])
            print(f"   {t:11s} amb {s['amb']:3d} clear {s['clear']:3d} | P {s['P']:.3f} R {s['R']:.3f} F1 {s['F1']:.3f} | clear questions flagged {s['FPR']:.3f}")
    print("PRECISE-LLM, same split:", PRECISE, "| its full set (1,149 / 2,670):", PRECISE_FULL)
    print("caveats: our scope / attachment rules were designed on this split and our vague word-group construction was developed on its vague part;\n"
          "         the scope / attachment databases have rule groups only (no LLM word groups built), so their false alarms are a lower bound.")
