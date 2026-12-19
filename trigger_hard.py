"""Real questions as Clear rows for rule groups, chosen by SQL pattern (no LLM).

A real Spider-train question was written for one SQL query. When that query has the SQL pattern of a rule group and reads
the group's elements, the question is about the group and its wording was enough for the annotator: label 1 (Clear).
trigger_real.py samples questions at random and leaves these out for some kinds, so a natural question with the pattern
("What is the average mpg of the cars with 4 cylinders?") had almost no Clear example next to the written Ambiguous ones.

    TRIG_GAPS=1 python trigger_hard.py [cap per database and kind]   -> .cache/trigpairs_hard.json  [(question, group text, 1)]
"""
import collections, json, random, re, sys
import either_both as EB
import group_rel as GR
import trigger_data as TD
import triggers as TR
from base_intents import SPIDER, load_database
from canon import column_classes
from vector_index import CACHE

ONE = r"order\s+by[^()]*limit\s+1\b|\b(max|min)\s*\("
KINDS = [  # (name of the kind, test on the group name, SQL pattern, elements the query must read: any / all)
    ("pooled or per group", lambda n: n.startswith("pooled or per group"), r"\bavg\s*\(", "any"),
    ("rows or distinct", lambda n: " - " in n and not n.startswith(("every ", "several named ")), r"\bcount\s*\(", "all"),
    ("best group", lambda n: n.startswith("best group"), ONE, "any"),
    ("top one or top few", lambda n: n == "top one or top few", ONE, "none"),
    ("two named values", lambda n: n.startswith("two named values"), r"\b(and|or)\b|intersect|union", "any"),
    ("join path", lambda n: n == "join path", r"\bjoin\b", "all"),
    ("in several tables", lambda n: n.endswith("in several tables") and not n.startswith("condition on"), r".", "one"),
    ("latest or all", lambda n: n.startswith("latest or all rows"), r".", "all"),
]


def kind_of(name: str):
    return next((k for k in KINDS if k[1](name)), None)


def pairs(cap: int = 8, seed: int = 0) -> list:
    rng = random.Random(seed)
    gold = collections.defaultdict(list)
    for r in json.load(open(SPIDER / "train_spider.json")):
        gold[r["db_id"]].append((r["question"], r["query"]))
    out, n = [], collections.Counter()
    for name in sorted(EB.group("spider")):
        try:
            db = load_database(name); cls = column_classes(db); ts = TR.triggers(db)
        except Exception:
            continue
        qs = list(gold.get(name, [])); rng.shuffle(qs)
        per = collections.Counter()
        for q, sql in qs:
            u = GR.used_columns(sql, db, cls)
            if u is None:
                continue
            used = {x.lower() for x in u}; tabs = {x.split(".")[0] for x in used}; s = sql.lower()
            for t in ts:
                k = kind_of(t["name"])
                if k is None or per[(k[0], t["name"])] >= cap or not re.search(k[2], s, flags=re.S) or not TR.cue_present(t, q):
                    continue
                touch = [(e.lower() in used) if "." in e else (e.lower() in tabs) for e in t["elements"]]
                ok = dict(any=any(touch), all=bool(touch) and all(touch), one=sum(touch) == 1, none=True)[k[3]]
                if ok:
                    out.append((q, TD.text(t), 1)); per[(k[0], t["name"])] += 1; n[k[0]] += 1
    print(len(out), dict(n))
    return out


if __name__ == "__main__":
    p = pairs(*(int(x) for x in sys.argv[1:2]))
    json.dump(p, open(CACHE / "trigpairs_hard.json", "w"))
    rng = random.Random(1)
    for q, t, _ in rng.sample(p, 12): print("  ", q[:90], "|", t.split(" ; ")[0])
