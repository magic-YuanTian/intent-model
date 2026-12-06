"""Real questions as negatives for triggers.

A real Spider-train question was written for one SQL query, so it is treated as not open for the
triggers of its database: "named" when its SQL touches an element of the trigger, "none" otherwise.
Exception: for a relation trigger (many-to-many, one-to-many) a question that uses all of its tables is
left out, because the SQL only shows which reading the annotator chose.
This anchors the reading model on real wording, which generated questions alone do not do.

    python trigger_real.py [per_db] [per_question]   -> .cache/trigpairs_real.json  [(question, trigger text, label)]
"""
import collections, json, random, sys
import either_both as EB
import group_rel as GR
import trigger_data as TD
import triggers as TR
from base_intents import SPIDER, load_database
from canon import column_classes
from vector_index import CACHE


def pairs(per_db: int = 40, per_q: int = 4, seed: int = 0) -> list:
    rng = random.Random(seed)
    gold = collections.defaultdict(list)
    for r in json.load(open(SPIDER / "train_spider.json")):
        gold[r["db_id"]].append((r["question"], r["query"]))
    out = []
    for name in sorted(EB.group("spider")):
        try:
            db = load_database(name); cls = column_classes(db); ts = TR.triggers(db)
        except Exception:
            continue
        if not ts:
            continue
        qs = gold.get(name, []); rng.shuffle(qs)
        by = collections.defaultdict(list)                # spread over trigger types
        for t in ts:
            by[(t["kind"], t["slot"], " ".join(t["name"].split(" ")[:3]) if t["kind"] != "E" else "")].append(t)
        n = 0
        for q, sql in qs:
            u = GR.used_columns(sql, db, cls)
            if u is None:
                continue
            used = {x.lower() for x in u}; tabs = {x.split(".")[0] for x in used}
            keys = list(by); rng.shuffle(keys)
            for k in keys[:per_q]:
                t = rng.choice(by[k])
                touch = [(e in used) if "." in e else (e in tabs) for e in t["elements"]]
                if t["name"].startswith(("two named values", "best group")):
                    # a real question on these tables may itself be open (its SQL shows one choice only): keep
                    # only questions that do not touch the place at all
                    if any(touch):
                        continue
                    out.append((q, TD.text(t), 0))
                elif t["kind"] == "O" and (t["slot"] in ("group", "aggregate") or t["name"].startswith("several named")):
                    # a relation between tables: the question is about it only if it uses every table, and
                    # then its SQL shows the reading the annotator chose, not whether the wording chose it
                    if all(touch):
                        continue
                    out.append((q, TD.text(t), 0))
                else:
                    out.append((q, TD.text(t), 1 if any(touch) else 0))
            n += 1
            if n >= per_db:
                break
    return out


if __name__ == "__main__":
    p = pairs(*(int(x) for x in sys.argv[1:3]))
    print(len(p), collections.Counter(y for _, _, y in p))
    json.dump(p, open(CACHE / "trigpairs_real.json", "w"))
