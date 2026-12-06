"""Training questions for the trigger types added after the coverage check (two named values, best group,
and-with-or, derived cut-offs, stored numbers found by a shared name part).

    python topup_new.py [n_databases]     # exports jobs of task trigdata_new4
"""
import collections, json, random, sys
import trigger_data as TD, triggers as TR
from base_intents import load_database
from vector_index import CACHE

NEW = ("two named values", "best group", "conditions joined", "cut-off on the number", "cut-off on the time")


def kind_of(t):
    return next((n for n in NEW if t["name"].startswith(n)), None)


if __name__ == "__main__":
    dbs = set()
    for t in ("train", "train2", "m2m", "scope"):
        dbs |= set(json.load(open(CACHE / f"trigdata_{t}_places.json")))
    dbs = sorted(dbs); random.Random(0).shuffle(dbs)
    chosen = {}
    for d in dbs[:int(sys.argv[1]) if len(sys.argv) > 1 else 60]:
        rng = random.Random(d); by = collections.defaultdict(list)
        for t in TR.triggers(load_database(d)):
            if kind_of(t):
                by[kind_of(t)].append(t)
        if by:
            chosen[d] = [rng.choice(v) for _, v in sorted(by.items())]     # one site of each new type per database
    TD.export("new4", list(chosen), chosen, n_open=2)
    print(len(chosen), "databases", collections.Counter(kind_of(t) for ts in chosen.values() for t in ts))
