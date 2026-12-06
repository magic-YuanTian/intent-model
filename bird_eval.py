"""Third source, BIRD dev (11 databases the pipeline never saw).  Detection with the fixed rule, checkpoint as set by JOINT_TAG.
    questions   BIRD dev's own 1,534 questions (taken as clear: an upper bound on false alarms, some need BIRD's "evidence" hint)
                and the questions an independent annotator wrote per database (task cover_gen_bird: 8 ambiguous, 4 clear)
    python bird_eval.py run      # model outputs -> .cache/bird_feats.pkl      (GPU)
    python bird_eval.py report
"""
import collections, json, pickle, sys
import numpy as np
from vector_index import CACHE

DEV = "/home/yuan/research/eval_frame/data/bird/dev.json"
OUT = CACHE / __import__("os").environ.get("BIRD_FEATS", "bird_feats.pkl")   # BIRD_FEATS: outputs of another checkpoint


def rows():
    import site_coverage as SC
    R = [dict(db="bird__" + x["db_id"], q=x["question"], label=False, src="bird dev") for x in json.load(open(DEV))]
    R += [dict(db=r["db"], q=r["q"], label=r["label"], src="written", kind=r["kind"]) for r in SC.questions("bird")]
    return R


def run():
    import detector as D
    R = rows(); F = {}
    for db in sorted({r["db"] for r in R}):
        qs = sorted({r["q"] for r in R if r["db"] == db}); d = D.Detector(db)
        for q, f in zip(qs, d.features(qs)):
            F[db, q] = f
        print(db, len(qs), flush=True); pickle.dump(F, open(OUT, "wb"))


def report():
    import detector as D, filter_eval as FE
    R = rows(); F = pickle.load(open(OUT, "rb")); P = json.load(open(CACHE / "group_probes_bird.json"))
    FE.OUT.update({db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in P.items()})
    for m, bad in FE.MODES.items():
        print(f"\n{m}")
        z = {(r["db"], r["q"]): D.score(FE.cut(F[r["db"], r["q"]], r["db"], bad), True) >= .5 for r in R}
        dev = [r for r in R if r["src"] == "bird dev"]; w = [r for r in R if r["src"] == "written"]
        print(f"  BIRD dev questions flagged: {100 * np.mean([z[r['db'], r['q']] for r in dev]):.1f}% of {len(dev)}")
        for db in sorted({r["db"] for r in dev}):
            x = [z[r["db"], r["q"]] for r in dev if r["db"] == db]; print(f"      {db:34s} {100 * np.mean(x):5.1f}% of {len(x)}")
        a = [r for r in w if r["label"]]; c = [r for r in w if not r["label"]]
        tp = sum(z[r["db"], r["q"]] for r in a); fp = sum(z[r["db"], r["q"]] for r in c)
        print(f"  written questions: recall {tp}/{len(a)} = {100 * tp / len(a):.0f}%, false alarms {fp}/{len(c)} = {100 * fp / len(c):.0f}%")
        # what fires on the dev questions
        k = collections.Counter()
        for r in dev:
            f = FE.cut(F[r["db"], r["q"]], r["db"], bad); t = [t for t in f["triggers"] if t["open"] >= .5]
            if D.score(f, True) >= .5:
                top = max(t, key=lambda t: t["open"]) if t else None
                k[(top["name"].split(" on ")[0].split(" - ")[0][:22] if top and top["open"] >= D.score(f, False) else "E word group")] += 1
        print("   flagged by:", k.most_common(8))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
