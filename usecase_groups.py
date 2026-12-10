"""Word groups from the offline construction + use-case matching to decide "left open or named" (pilot, 20 databases).

For every strong word group (strength >= 0.5) of the database and every phrase of the question: similarity of the phrase to
each member's use-case phrases.  both = a phrase close to every member; pref = the largest difference between members over
the phrases (a clear question has a phrase that prefers one member).  Open by matching: both >= a and pref <= t, with
a, t chosen on the few-shot databases.

    python usecase_groups.py <bge|aw> [names]      # names: member names only, no use cases
"""
import itertools, pickle, sys
import numpy as np
import curve as C, detector as Dt, emb_match as M, triggers as TR, usecase_match as UM
from vector_index import CACHE


def main(model="bge", texts="usecases"):
    E = M.Emb("t10" if model == "aw" else model)
    if model == "aw":
        import torch, joint as J
        net = J.Net(); net.load_state_dict(torch.load(CACHE / "joint_AW10.pt", map_location="cpu")); E.enc = net.enc.eval()
    if texts == "names":
        for d in UM.U.values():
            for x in d.values(): x["w"] = []
    R, cache = {}, {}
    for split, dbs in (("dev", UM.DEV), ("test", UM.TEST)):
        rows = []
        for f in pickle.load(open(CACHE / f"detfeats_AW10_ambrosia-{split}.pkl", "rb")):
            if f["db"] not in dbs: continue
            D = cache.get(f["db"]) or cache.setdefault(f["db"], UM.DB(E, f["db"])); ix = {e: i for i, e in enumerate(D.el)}
            G = UM.grams(f["q"]); S = D.per_el(E([g for g, _ in G]) @ D.wv.T, D.wo); gs = []
            for g, a in zip(f["groups"], C.all_groups(f)):
                m = [ix[x.lower()] for x in g["members"] if x.lower() in ix]
                if a["strength"] < 0.5 or len(m) < len(g["members"]): continue
                gs.append(dict(both=float(S[:, m].min(1).max()), pref=float((S[:, m].max(1) - S[:, m].min(1)).max()), open=a["open"]))
            rows.append(dict(y=bool(f["label"]), gs=gs, trig=max([t["open"] for t in TR.current(f)], default=0.0), ours=Dt.score(f), words=C.our_score(f)))
        R[split] = rows
    yd, yt = [r["y"] for r in R["dev"]], [r["y"] for r in R["test"]]
    print(f"[{model}, {texts}] few-shot {len(yd)} questions ({sum(yd)} ambiguous), test {len(yt)} ({sum(yt)} ambiguous); strong word groups per question {np.mean([len(r['gs']) for r in R['test']]):.1f}")
    sim = lambda r, t: any(g["both"] >= t[0] and g["pref"] <= t[1] for g in r["gs"])
    V = {"our detector (word groups + rule groups)": (lambda r, t: r["ours"] >= .5, None),
         "our word groups only": (lambda r, t: r["words"] >= .5, None),
         "matching only, on our word groups": (sim, 1),
         "matching on word groups + our rule groups": (lambda r, t: sim(r, t) or r["trig"] >= .5, 1),
         "word group open by model AND by matching, + rule groups": (lambda r, t: any(g["open"] >= .5 and g["both"] >= t[0] and g["pref"] <= t[1] for g in r["gs"]) or r["trig"] >= .5, 1)}
    grid = list(itertools.product(np.arange(0.4, 0.96, 0.05), np.arange(0.02, 0.41, 0.02)))
    for n, (rule, tune) in V.items():
        t = max(grid, key=lambda t: UM.f1(yd, [rule(r, t) for r in R["dev"]])) if tune else (0, 0)
        print(f"   {n:58s} {'a %.2f t %.2f' % t if tune else '             '}  few-shot F1 {UM.f1(yd, [rule(r, t) for r in R['dev']]):5.1f}   test {M.prf(yt, [rule(r, t) for r in R['test']])}")
    print("   test questions with no strong word group:", sum(not r["gs"] for r in R["test"]), "of which ambiguous", sum(r["y"] and not r["gs"] for r in R["test"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
