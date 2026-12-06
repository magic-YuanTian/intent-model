"""Dump everything needed to score ambiguity methods, once per database, for fast iteration.

For every AmbiQT-style variant (dev split: modifications.json, held-out split:
modifications_heldout.json) and every original database, saves per question:
  P   calibrated P(base intent | question)            [q, atoms]
  X   cross-encoder logits                            [q, atoms]
  W   look-alike strength between atoms (no floor)    [atoms, atoms]
  label: the gold SQL uses the doubled column (variants only)

    python amb_dump.py dev|heldout
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np

import structure
from ambiqt import ROOT, SPIDER
from confusable import atom_alternatives
from coverage import decompose
from final import calibrator, with_xenc
from hybrid import load
from predict import CATALOGUES, slot_index
from stack import features

CAT = "full"


def dump(split: str) -> None:
    mods = json.load(open(ROOT / ("modifications.json" if split == "dev" else "modifications_heldout.json")))
    path = structure.CACHE / f"amb_dump_{split}.pkl"
    nets, cal = calibrator(CAT, use_xenc=True)
    dev = json.load(open(SPIDER / "dev.json"))
    prob = lambda d: np.mean([c(features(d, nets)) for c in cal], 0)
    out = {"variants": [], "originals": {}}

    def pack(d, name):
        return dict(name=name, atoms=[tuple(a) for a in d["atoms"]], slots=slot_index(d["atoms"]),
                    P=prob(d), X=d["X"], W=atom_alternatives(name, d["atoms"], "schema", 0.0),
                    qs=d["gold"], G=d["G"])

    for db in sorted({m["db"] for m in mods}):
        d = with_xenc(load(db, CATALOGUES[CAT], canon=True))
        out["originals"][db] = pack(d, db)
        out["originals"][db]["db_obj"] = None
        print("original", db, flush=True)
    for m in mods:
        qs = [(r["question"], r["query"]) for r in dev if r["db_id"] == m["db"]]
        d = with_xenc(load(m["name"], CATALOGUES[CAT], canon=True, questions=qs))
        orig_db = load(m["db"], CATALOGUES[CAT], canon=True)["db"]
        target = f"{m['table']}.{m['column']}"
        label = []
        for _, sql in qs:
            try:
                label.append(any(a[0] != "join" and a[-1] == target for a in decompose(sql, orig_db)[0]))
            except Exception:
                label.append(None)
        v = pack(d, m["name"])
        v.update(mod=m, label=label, syn=[f"{m['table']}.{s}" for s in m["synonyms"]])
        out["variants"].append(v)
        print("variant", m["name"], len(qs), sum(bool(x) for x in label), flush=True)
    pickle.dump(out, open(path, "wb"), protocol=4)




def dump_disamb(split: str) -> None:
    """P and X for the disambiguated rewrites, on their variant database."""
    rows = json.load(open(structure.CACHE / f"disamb_{split}.json"))
    nets, cal = calibrator(CAT, use_xenc=True)
    prob = lambda d: np.mean([c(features(d, nets)) for c in cal], 0)
    out = {}
    for name in sorted({r["db"] for r in rows}):
        qs = [(r["q"], "") for r in rows if r["db"] == name]
        d = with_xenc(load(name, CATALOGUES[CAT], canon=True, questions=qs))
        out[name] = dict(qs=[q for q, _ in qs], P=prob(d), X=d["X"], atoms=[tuple(a) for a in d["atoms"]])
        print("disamb", name, len(qs), flush=True)
    pickle.dump(out, open(structure.CACHE / f"amb_dump_disamb_{split}.pkl", "wb"), protocol=4)




def dump_tables() -> None:
    """Table-synonym and table-split variants (ambiqt2.py): same arrays, look-alikes from 'schemax'."""
    import ambiqt2
    mods = json.load(open(ROOT / ambiqt2.OUT))
    nets, cal = calibrator(CAT, use_xenc=True)
    dev = json.load(open(SPIDER / "dev.json"))
    prob = lambda d: np.mean([c(features(d, nets)) for c in cal], 0)
    out = {"variants": []}
    for m in mods:
        if not (structure.CACHE / f"catalogue4b_{m['name']}.json").exists():
            print("not built", m["name"], flush=True)
            continue
        qs = [(r["question"], r["query"]) for r in dev if r["db_id"] == m["db"]]
        d = with_xenc(load(m["name"], CATALOGUES[CAT], canon=True, questions=qs))
        orig_db = load(m["db"], CATALOGUES[CAT], canon=True)["db"]
        label = []
        for _, sql in qs:
            try:
                label.append(ambiqt2.is_ambiguous(m, decompose(sql, orig_db)[0]))
            except Exception:
                label.append(None)
        out["variants"].append(dict(name=m["name"], kind=m["kind"], mod=m, atoms=[tuple(a) for a in d["atoms"]],
                                    P=prob(d), X=d["X"], W=atom_alternatives(m["name"], d["atoms"], "schemax", 0.0),
                                    qs=qs, label=label))
        print("variant", m["kind"], m["name"], len(qs), sum(bool(x) for x in label), flush=True)
    pickle.dump(out, open(structure.CACHE / "amb_dump_tables.pkl", "wb"), protocol=4)


def dump_ambrosia(split: str = "test") -> None:
    """AMBROSIA test questions on their own databases; look-alikes from 'schemax'; styled catalogue."""
    import ambrosia
    rows = ambrosia.test_rows(split=split)
    nets, cal = calibrator("styled", use_xenc=True)
    prob = lambda d: np.mean([c(features(d, nets)) for c in cal], 0)
    out = {"dbs": []}
    for name in sorted({r["db"] for r in rows}):
        if not (structure.CACHE / f"catalogue3_{name}.json").exists():
            print("not built", name, flush=True)
            continue
        sub = [r for r in rows if r["db"] == name]
        qs = [(r["question"], r["gold_first"]) for r in sub]
        d = with_xenc(load(name, CATALOGUES["styled"], canon=True, questions=qs))
        out["dbs"].append(dict(name=name, atoms=[tuple(a) for a in d["atoms"]], P=prob(d), X=d["X"],
                               W=atom_alternatives(name, d["atoms"], "schemax", 0.0), qs=qs,
                               label=[r["label"] for r in sub], config=[r["db_config"] for r in sub]))
        print("ambrosia", name, len(sub), flush=True)
    tag = "ambrosia" if split == "test" else "ambrosiadev"
    pickle.dump(out, open(structure.CACHE / f"amb_dump_{tag}.pkl", "wb"), protocol=4)


if __name__ == "__main__":
    if sys.argv[1] == "tables":
        dump_tables()
    elif sys.argv[1] == "ambrosia":
        dump_ambrosia()
    elif sys.argv[1] == "ambrosiadev":
        dump_ambrosia("few_shot_examples")
    elif len(sys.argv) > 2 and sys.argv[2] == "disamb":
        dump_disamb(sys.argv[1])
    else:
        dump(sys.argv[1])
