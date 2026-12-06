"""Training pairs for the reading head on triggers: generated questions + real questions, balanced.

Generated questions (trigger_pairs.py) carry the positives of every trigger type; real Spider-train
questions (trigger_real.py) only say "not open".  If one type has far more real pairs than generated
ones the model learns that this type is never open (this happened to many-to-many triggers: 50 open
examples against 1,300 real "none" pairs gave recall 0).  Rule: per trigger type, at most RATIO real
pairs for each generated pair.

    python trigger_mix.py <out name> <generated tag> ...   -> .cache/trigpairs_<out name>.json
"""
import collections, json, random, sys
from vector_index import CACHE

RATIO = 1.0
REPEAT = 2          # generated pairs are few next to the 35k element-group pairs; show them twice


def ttype(text: str) -> str:
    head, name = text.split(":", 1)
    first = name.split()[0]
    if head.startswith("E any"):
        return head
    if head == "O aggregate":
        return head + (" stored" if first == "stored" else " best group" if first == "best" else " each or total" if first == "each" else " one-to-many")
    if head == "X filter" and (" the number of " in name or " the time between " in name):
        return head + " derived cut-off"
    return head + " " + first


def mix(tags: list[str], seed: int = 0) -> list:
    rng = random.Random(seed)
    gen = [tuple(x) for t in tags for x in json.load(open(CACHE / f"trigpairs_{t}.json"))]
    real = [tuple(x) for x in json.load(open(CACHE / "trigpairs_real.json"))]
    ng = collections.Counter(ttype(t) for _, t, _ in gen)
    by = collections.defaultdict(list)
    for x in real:
        by[ttype(x[1])].append(x)
    keep = []
    for k, xs in by.items():
        rng.shuffle(xs)
        keep += xs[:int(RATIO * ng.get(k, 0))]
    print("type: generated (open) / real kept of available")
    for k in sorted(set(ng) | set(by)):
        print(f"  {k:22s} {ng.get(k, 0):5d} ({sum(1 for _, t, y in gen if ttype(t) == k and y == 2):4d}) / {min(len(by.get(k, [])), int(RATIO * ng.get(k, 0))):5d} of {len(by.get(k, []))}")
    return gen * REPEAT + keep


if __name__ == "__main__":
    out = mix(sys.argv[2:])
    json.dump(out, open(CACHE / f"trigpairs_{sys.argv[1]}.json", "w"))
    print(len(out), "pairs", collections.Counter(y for _, _, y in out))
