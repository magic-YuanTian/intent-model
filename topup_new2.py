"""Training questions for the two gaps the fresh independent set showed (RECIPE.md, "Fresh independent set"):
the new trigger `each or total in <table>`, and attachment written with "or" ("A or B with <condition>").

    python topup_new2.py [n_databases]     # exports jobs of task trigdata_new5 (databases not used by topup_new.py first)
"""
import collections, json, random, sys
import trigger_data as TD, triggers as TR
from base_intents import load_database
from vector_index import CACHE

TYPES = ("each or total", "kinds of", "condition on")
NOTE = """
Special instructions for this batch:
- For a place named "kinds of ..." or "condition on ...": join the two things with OR, never with "and"
  (for example "pending or approved loans with an amount over 45000", "action or comedy films directed by
  Jane Smith", "either managers or engineers hired after 2015"). The open question leaves it open whether
  the condition belongs to the last-named one only or to both; each rewrite makes one of them certain.
- For a place named "each or total ...": the open question asks for a quantity of something that has
  several rows ("what is the weight of Linda's pets", "how many viewers does channel 700 have", "what did
  customer 12 pay") without saying whether it wants the value of each row, the total, or the average.
  Write THREE rewrites for each open question here, one per reading (0, 1 and 2)."""


def kind_of(t):
    return next((n for n in TYPES if t["name"].startswith(n)), None)


if __name__ == "__main__":
    dbs = set()
    for t in ("train", "train2", "m2m", "scope"):
        dbs |= set(json.load(open(CACHE / f"trigdata_{t}_places.json")))
    dbs = sorted(dbs); random.Random(0).shuffle(dbs)
    dbs = dbs[60:] + dbs[:60]                                             # topup_new.py used the first 60
    chosen = {}
    for d in dbs[:int(sys.argv[1]) if len(sys.argv) > 1 else 60]:
        rng = random.Random(d); by = collections.defaultdict(list)
        for t in TR.triggers(load_database(d)):
            if kind_of(t):
                by[kind_of(t)].append(t)
        if by:
            chosen[d] = [rng.choice(v) for _, v in sorted(by.items())]     # one site of each type per database
    TD.export("new5", list(chosen), chosen, n_open=2, note=NOTE)
    print(len(chosen), "databases", collections.Counter(kind_of(t) for ts in chosen.values() for t in ts))
