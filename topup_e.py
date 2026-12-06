"""Targeted top-up of training questions for two element triggers that had too few open examples:
join path (two foreign keys between the same tables; 24 open questions in all of training) and the
same column name in several tables.  Every join trigger of the training databases gets 3 open
questions; up to 3 not-yet-used same-name triggers per database get 3 as well.

    python topup_e.py        # exports jobs of task trigdata_etop
"""
import collections, json, random
import trigger_data as TD, triggers as TR
from base_intents import load_database
from vector_index import CACHE

if __name__ == "__main__":
    done, dbs = collections.defaultdict(set), set()
    for t in ("train", "train2", "m2m", "scope"):
        for d, ts in json.load(open(CACHE / f"trigdata_{t}_places.json")).items():
            dbs.add(d); done[d] |= {TD.text(x) for x in ts}
    chosen = {}
    for d in sorted(dbs):
        ts = [t for t in TR.triggers(load_database(d)) if t["kind"] == "E"]
        join = [t for t in ts if t["slot"] == "join"]
        same = [t for t in ts if t["slot"] != "join" and TD.text(t) not in done[d]]
        random.Random(d).shuffle(same)
        if join or same:
            chosen[d] = join + same[:3]
    TD.export("etop", list(chosen), chosen, n_open=3)
    print(len(chosen), "databases", collections.Counter("join" if t["slot"] == "join" else "same-name" for ts in chosen.values() for t in ts))
