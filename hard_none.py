"""Hard "does not concern this group" rows for the read head, from data the recipe already has (no LLM, no new database).

Found on BIRD dev (bird_fa.py): the read head calls a word group open on questions that do not use it.  The 'none' rows of the
recipe are a random sample of (real question, group) pairs, of which about one in nine is hard, and for an open rewrite the
'none' group is always on other tables.  This file adds
    a. real questions that share a content word with the group's words AND whose SQL uses the group's table, but no member
    b. open rewrites paired with another group on the SAME table that shares no member

    python hard_none.py [n_a]      # -> .cache/hard_none.json, rows (question, group text, 0), same text format as group_read.data
"""
import json, pickle, random, re, sys
from vector_index import CACHE

STOP = set("a an the of to in on for by with and or is are was were be it its their they them this that those these what which who whom how many much do does did have has had from at as than more most less least each every all any some not no per into over under between".split())


def words(s):
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in re.findall(r"[a-z]+", s.lower())} - STOP


def hard(r):
    tabs = {m.split(".")[0] for m in r["members"]}
    return bool(words(r["q"]) & words(r["phrase"])) and bool(tabs & set(re.findall(r"[a-z_0-9]+", r["sql"].lower())))


def build(n_a=4000, seed=10):
    import collections
    import group_read as RD
    rng = random.Random(f"hard:{seed}")
    rows = pickle.load(open(CACHE / "real_group_labels.pkl", "rb"))
    rw = [x for x in pickle.load(open(CACHE / "real_rewrites_strong.pkl", "rb")).values()
          if x["vague"] and x.get("by") and x["vague"].strip().lower() != x["q"].strip().lower()]
    a = [r for r in rows if r["label"] == "none" and hard(r)]
    out = [(r["q"], RD.gtext(r["members"], r["kind"], r["phrase"], rng), 0) for r in rng.sample(a, min(n_a, len(a)))]
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["db"]]["|".join(r["members"])] = r
    nb = 0
    for x in rw:
        t = {m.split(".")[0] for m in x["members"]}
        c = [r for r in by[x["db"]].values() if not (set(r["members"]) & set(x["members"])) and ({m.split(".")[0] for m in r["members"]} & t)]
        if c:
            r = rng.choice(c); out.append((x["vague"], RD.gtext(r["members"], r["kind"], r["phrase"], rng), 0)); nb += 1
    print(f"hard 'none' rows: {len(a)} available of kind a, {len(out) - nb} taken; {nb} of kind b (of {len(rw)} open rewrites); total {len(out)}")
    return out


if __name__ == "__main__":
    json.dump(build(int(sys.argv[1]) if len(sys.argv) > 1 else 4000), open(CACHE / "hard_none.json", "w"))
