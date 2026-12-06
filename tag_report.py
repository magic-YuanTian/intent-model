"""All detection numbers of one checkpoint in one block (question-level flag, fixed rule 0.5).
    JOINT_TAG=<tag> [JOINT_MODEL=<backbone>] python tag_report.py score     # GPU: computes every missing feature cache
    JOINT_TAG=<tag> python tag_report.py                                    # reads the caches
"""
import json, os, pickle, sys
import numpy as np
import precise_compare as PC

FE, A, D, DE, EK = PC.FE, PC.A, PC.D, PC.DE, PC.EK
SPLITS = ("ambrosia-dev", "ambiqt-dev", "ambrosia-test", "ambiqt-heldout", "ambiqt-tables")
BIRD = FE.CACHE / f"bird_feats_{DE.TAG}.pkl" if DE.TAG != "G10" else FE.CACHE / "bird_feats.pkl"


def score():
    import bird_eval as BE
    for s in SPLITS:
        DE.feats(s); print(s, flush=True)
    rows = A.test_rows(types=("scope", "attachment"), split="few_shot_examples")
    EK.cached("scope_att", lambda: EK.feats([(r["db"], r["question"]) for r in rows])); print("few-shot scope / attachment", flush=True)
    PC.test_feats(); print("test scope / attachment", flush=True)
    if not BIRD.exists():
        BE.OUT = BIRD; BE.run()


def show():
    import bird_eval as BE
    st = lambda rs: PC.stats(rs); f = lambda s: f"P {s['P']:.3f} R {s['R']:.3f} F1 {s['F1']:.3f} FA {s['FPR']:.3f}"
    print(f"== checkpoint {DE.TAG}")
    R = PC.rows(()); print(f"AMBROSIA few-shot (128/295)   {f(st(R))}")
    F = PC.test_feats()
    T = [(r["ambig_type"], bool(r["label"]), D.score(F[(r["db"], r["question"])], True)) for r in A.test_rows(types=("scope", "attachment"), split="test") if (r["db"], r["question"]) in F]
    T += [("vague", bool(x["label"]), D.score(x, True)) for x in DE.feats("ambrosia-test")]
    print(f"AMBROSIA test (1,149/2,670)   {f(st(T))}")
    for t in ("attachment", "scope", "vague"):
        print(f"   {t:26s} {f(st([r for r in T if r[0] == t]))}")
    for s in ("ambiqt-dev", "ambiqt-heldout", "ambiqt-tables"):
        print(f"{s:29s} {f(st([('', bool(x['label']), D.score(x, True)) for x in DE.feats(s)]))}")
    if BIRD.exists():
        Fb = pickle.load(open(BIRD, "rb")); P = json.load(open(FE.CACHE / "group_probes_bird.json"))
        FE.OUT.update({db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in P.items()})
        z = lambda r: D.score(FE.cut(Fb[r["db"], r["q"]], r["db"], ("same",)), True) >= .5; Rb = BE.rows()
        dev = [r for r in Rb if r["src"] == "bird dev"]; amb = [r for r in Rb if r["src"] == "written" and r["label"]]; clr = [r for r in Rb if r["src"] == "written" and not r["label"]]
        print(f"BIRD dev flagged {100 * np.mean([z(r) for r in dev]):.1f}% | written recall {sum(map(z, amb))}/{len(amb)} | written false alarms {sum(map(z, clr))}/{len(clr)}")


if __name__ == "__main__":
    score() if sys.argv[1:] == ["score"] else show()
