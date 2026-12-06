"""Dump calibrated probabilities and score matrices for all dev databases, for fast iteration."""
import json, pickle
import numpy as np
import structure
from final import calibrator
from hybrid import load, s_ridge
from predict import CATALOGUES, slot_index
from stack import features

nets, cal = calibrator("full")
out = []
for name in json.load(open(structure.CACHE / "splits.json"))["dev"]:
    d = load(name, CATALOGUES["full"], canon=True)
    F = features(d, nets)
    out.append(dict(name=name, gold=d["gold"], atoms=d["atoms"], slots=slot_index(d["atoms"]), G=d["G"],
                    P=np.mean([c(F) for c in cal], 0), R=s_ridge(d, 0.3), V=d["V"], Q=d["Q"], C=d["C"], M=d["M"],
                    cat=[(c["question"], c["sql"]) for c in d["cat"]]))
    print(name, flush=True)
pickle.dump(out, open(structure.CACHE / "dev_dump_full.pkl", "wb"))
