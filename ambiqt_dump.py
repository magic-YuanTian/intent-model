"""Dump per-question score matrices on the AmbiQT-style databases, for fast iteration."""
import json, pickle
import numpy as np
import structure
from ambiqt import ROOT, SPIDER
from coverage import decompose
from final import calibrator
from hybrid import load, s_cat, s_knn, s_ridge
from predict import CATALOGUES, slot_index
from stack import features

nets, cal = calibrator()
dev = json.load(open(SPIDER / "dev.json"))
out = []
for m in json.load(open(ROOT / "modifications.json")):
    qs = [(r["question"], r["query"]) for r in dev if r["db_id"] == m["db"]]
    orig = load(m["db"], CATALOGUES["styled"], canon=True)
    d = load(m["name"], CATALOGUES["styled"], canon=True, questions=qs)
    target = f"{m['table']}.{m['column']}"
    amb = []
    for q, sql in qs:
        try:
            amb.append(any(a[0] != "join" and a[-1] == target for a in decompose(sql, orig["db"])[0]))
        except Exception:
            amb.append(False)
    syn = [f"{m['table']}.{s}" for s in m["synonyms"]]
    out.append(dict(m=m, qs=qs, atoms=d["atoms"], slots=slot_index(d["atoms"]), amb=np.array(amb),
                    P=np.mean([c(features(d, nets)) for c in cal], 0), R=s_ridge(d, 0.3), Cm=s_cat(d, False),
                    K=s_knn(d, 30, 0.05), V=d["V"], syn=np.array([a[-1] in syn for a in d["atoms"]]),
                    Q=d["Q"], C=d["C"], M=d["M"]))
    print(m["name"], len(qs), sum(amb))
pickle.dump(out, open(structure.CACHE / "ambiqt_dump.pkl", "wb"))
