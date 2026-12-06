"""Generated trigger questions (trigger_data.py) -> training pairs (question, trigger text, label).
label: 0 none, 1 named (one reading selected), 2 open.
Each question is paired with its own trigger, and as "none" with other triggers of the same database:
ones that share no table with it, and - for questions that are not open - ones of a different type on
the same tables (so the model learns which place a question is about, not only whether it is vague).

    python trigger_pairs.py <tag> [<tag> ...]     -> .cache/trigpairs_<tag>.json
"""
import collections, json, random, re, sys
import trigger_data as TD
import triggers as TR
from vector_index import CACHE


def ttype(t):
    return (t["kind"], t["slot"], t["name"].split(" ")[0] if t["kind"] != "E" else "")


NEAR = int(__import__("os").environ.get("NEAR", "1"))
LATER = int(__import__("os").environ.get("LATER", "1"))     # a question that is not open gets this many "none" pairs with
NEW_TYPES = ("two named values", "best group", "conditions joined", "cut-off on the number", "cut-off on the time", "each or total")   # such sites
QUANT = re.compile(r"\b(every|each|all|any)\b")


def old_m2m(t) -> bool:
    """A many-to-many trigger in its first form (one trigger, three readings)."""
    return t["kind"] == "O" and t["slot"] == "group" and len(t["readings"]) == 3


def text(t, q="", label="", reading=None) -> str:
    """The trigger text for training.  First-form many-to-many triggers are rewritten into the two current
    ones: readings 1 and 2 (shared by the named ones / any of them) belong to the conjunction trigger,
    reading 0 (for each) to the quantifier trigger; an open question goes by its wording."""
    if not old_m2m(t):
        return TD.text(t)
    scope, conj = TR.many_to_many(*t["elements"])
    if label == "named":
        return TD.text(scope if reading in (0, None) else conj)
    return TD.text(scope if QUANT.search(q.lower()) else conj)


def pairs(tag: str, seed: int = 0) -> list:
    rows = json.load(open(CACHE / f"trigdata_{tag}.json")); pl = TD.places(tag); rng = random.Random(seed); out = []
    tabs = lambda els: {e.split(".")[0] for e in els}
    later = {}
    for r in rows:
        ts = pl[r["db"]]
        own = next((t for t in ts if TD.text(t) == r["trigger"]), None)
        if r["label"] != "plain" and own is not None:
            out.append((r["q"], text(own, r["q"], r["label"], r.get("reading")), 2 if r["label"] == "open" else 1))
            if old_m2m(own) and r["label"] == "named":          # a selected reading is "none" for the sibling trigger
                sib = [x for x in TR.many_to_many(*own["elements"]) if TD.text(x) != out[-1][1]][0]
                out.append((r["q"], TD.text(sib), 0))
        far = [t for t in ts if t is not own and not (tabs(t["elements"]) & tabs(r["elements"]))]
        near = [t for t in ts if t is not own and own is not None and (tabs(t["elements"]) & tabs(r["elements"]))
                and (r["label"] == "named" and NEAR > 1 or ttype(t) != ttype(own))]
        k = 4 if r["label"] == "plain" else 2
        neg = rng.sample(far, min(k, len(far)))
        if r["label"] == "named":
            neg += rng.sample(near, min(NEAR, len(near)))   # a question that selects a reading here is not open for the other places on the same tables
        out += [(r["q"], text(t, r["q"]), 0) for t in neg]
        if r["label"] == "named" and LATER:                # sites of types added after this tag was written
            if r["db"] not in later:
                from base_intents import load_database
                listed = {TD.text(t) for t in ts}
                later[r["db"]] = [t for t in TR.triggers(load_database(r["db"]))
                                  if t["name"].startswith(NEW_TYPES) and TD.text(t) not in listed]
            typ = collections.defaultdict(list)
            for t in later[r["db"]]:
                typ[next(n for n in NEW_TYPES if t["name"].startswith(n))].append(t)
            for k in rng.sample(sorted(typ), min(LATER, len(typ))):          # one site of a type, types equally likely
                out.append((r["q"], TD.text(rng.choice(typ[k])), 0))
    return out


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        p = pairs(tag)
        print(tag, len(p), collections.Counter(y for _, _, y in p))
        json.dump(p, open(CACHE / f"trigpairs_{tag}.json", "w"))
