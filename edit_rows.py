"""Training rows made by string operations and by the reference SQL (no LLM), for two failures measured on 2026-12-06.

clar   an open question followed by one of the group's readings stated in words is NAMED for that group; followed by a reading of
       a different kind of group it stays OPEN.  Four wordings; "Here I mean: ..." is kept out (score_edits.py tests with it).
ends   a natural question whose reference SQL does not use both tables of a rule group "A - B" (count across the relation: rows
       or distinct) does not involve that decision: NONE.

    python edit_rows.py clar     # -> .cache/clar1_pairs.json
    python edit_rows.py clar2    # -> .cache/clar2_pairs.json (clar plus: a reading of another group changes nothing)
    python edit_rows.py ends     # -> .cache/ends_none.json
"""
import collections, json, pickle, random, re, sys
from vector_index import CACHE

FORMS = ("{q} I mean {r}.", "{q} ({r})", "{q} To be clear: {r}.", "{q} By this I mean {r}.")


def say(r):
    r = r.strip().rstrip(".")
    m = re.fullmatch(r"([a-z0-9_ ]+)\.([a-z0-9_ \-()/%]+)", r)                 # a column: table.column -> "the column of table"
    return f"the {m.group(2).replace('_', ' ')} of {m.group(1).replace('_', ' ')}" if m else r


def clar():
    rng = random.Random(0); out = []
    rows = [x for f in ("gaps1_pairs.json", "scope23_pairs.json") for x in json.load(open(CACHE / f)) if x[2] == 2]
    big = [x for x in json.load(open(CACHE / "trigpairs_bal5.json")) if x[2] == 2]; rng.shuffle(big); rows += big[:2500]
    kind = lambda t: t.split(":")[0]
    other = collections.defaultdict(list)
    for q, t, _ in rows:
        other[kind(t)].append(t)
    for q, t, _ in rows:
        if " ; readings: " not in t:
            continue
        rs = [r for r in t.split(" ; readings: ")[1].split(" | ") if r.strip()]
        if len(rs) < 2:
            continue
        out.append([rng.choice(FORMS).format(q=q, r=say(rng.choice(rs))), t, 1])
        if rng.random() < .5:                                                  # a reading of another kind of group settles nothing here
            k2 = rng.choice([k for k in other if k != kind(t)]); t2 = rng.choice(other[k2])
            out.append([rng.choice(FORMS).format(q=q, r=say(rng.choice(t2.split(" ; readings: ")[1].split(" | ")))), t, 2])
    rng.shuffle(out); json.dump(out, open(CACHE / "clar1_pairs.json", "w"))
    print(len(out), "rows:", collections.Counter(y for _, _, y in out)); [print("  ", x) for x in out[:4]]


def clar2():
    """Same as clar, with the missing half: a stated reading of ANOTHER group of the same database changes nothing, whatever the
    label was (none stays none, named stays named, open stays open).  clar had this only for open rows, and the model then
    read "question + added statement" as open for unrelated rule groups (SJ10: other decisions raised in 27 of 183 edits)."""
    rng = random.Random(0); out = []
    big = json.load(open(CACHE / "trigpairs_bal5.json"))
    rows = [x for f in ("gaps1_pairs.json", "scope23_pairs.json", "gaps1_none.json") for x in json.load(open(CACHE / f))] + big
    rd = lambda t: [r for r in t.split(" ; readings: ")[1].split(" | ") if r.strip()] if " ; readings: " in t else []
    same = collections.defaultdict(set)                                        # groups paired with the same question: same database
    for q, t, _ in rows:
        same[q].add(t)
    add = lambda q, r: rng.choice(FORMS).format(q=q, r=say(r))
    by = collections.defaultdict(list)
    for x in rows:
        by[x[2]].append(x)
    for y in by:
        rng.shuffle(by[y])
    for q, t, _ in by[2][:3000]:                                               # its own reading stated: named
        if len(rd(t)) >= 2:
            out.append([add(q, rng.choice(rd(t))), t, 1])
    for y, n in ((0, 3000), (2, 1500), (1, 1000)):                             # a reading of another group stated: unchanged
        k = 0
        for q, t, _ in by[y]:
            alt = [r for t2 in same[q] if t2 != t for r in rd(t2) if r not in rd(t)]
            if alt and k < n:
                out.append([add(q, rng.choice(alt)), t, y]); k += 1
    rng.shuffle(out); json.dump(out, open(CACHE / "clar2_pairs.json", "w"))
    print(len(out), "rows:", collections.Counter(y for _, _, y in out)); [print("  ", x) for x in out[:6]]


def ends():
    import trigger_data as TD, triggers as TR
    from base_intents import load_database
    R = pickle.load(open(CACHE / "real_group_labels.pkl", "rb")); by = collections.defaultdict(dict); rng = random.Random(0); out = []
    for r in R:
        by[r["db"]][r["q"]] = r["sql"]
    for db in sorted(by):
        try:
            d = load_database(db); ts = [t for t in TR.triggers(d) if " - " in t["name"]]
        except Exception as e:
            continue
        for t in ts:
            tabs = {(d.columns[e].table if e in d.columns else e).lower() for e in t["elements"] if e in d.columns or e in d.tables}
            if len(tabs) < 2:
                continue
            qs = [q for q, sql in by[db].items() if not tabs <= set(re.findall(r"[a-z_][a-z0-9_]*", sql.lower()))]
            out += [[q, TD.text(t), 0] for q in rng.sample(qs, min(4, len(qs)))]
    rng.shuffle(out); json.dump(out, open(CACHE / "ends_none.json", "w"))
    print(len(out), "rows in", len({x[1] for x in out}), "groups"); [print("  ", x) for x in out[:3]]


def grid(tag="grid1"):
    """Rows for the two rule kinds of triggers.grid_triggers (TRIG_GAPS=2).
    grid1_pairs.json   written questions (trigger_data, task trigdata_<tag>): open -> 2, reworded to one reading -> 1
    grid1_none.json    a. plain questions, and written questions of the other kind of place, of the same database -> 0
                       b. real Spider training questions labelled by their reference SQL:
                          "top one or top few":  no ORDER BY ... LIMIT -> 0;  LIMIT n -> 1 (the question settles how many)
                          "all or one kind of T by C":  C used -> 1;  T not used, or T used without C -> 0 (the benchmark's
                          questions are taken as clear, as for every other group of the recipe)"""
    import os; os.environ["TRIG_GAPS"] = "2"
    import trigger_data as TD, triggers as TR
    from base_intents import load_database
    rng = random.Random(0); R = json.load(open(CACHE / f"trigdata_{tag}.json")); pairs, none = [], []
    fam = lambda t: "top" if "top one or top few" in t else "kind"
    by = collections.defaultdict(list)
    for r in R:
        by[r["db"]].append(r)
    for db, rs in by.items():
        trig = sorted({r["trigger"] for r in rs if r["trigger"]})
        for r in rs:
            if r["label"] in ("open", "named"):
                pairs.append([r["q"], r["trigger"], 2 if r["label"] == "open" else 1])
                none += [[r["q"], t, 0] for t in trig if fam(t) != fam(r["trigger"]) and (fam(t) == "kind" or not TR.SUPER.search(r["q"].lower()))][:1]
            else:
                none += [[r["q"], t, 0] for t in rng.sample(trig, min(2, len(trig)))]
    real = pickle.load(open(CACHE / "real_group_labels.pkl", "rb")); sq = collections.defaultdict(dict)
    for r in real:
        sq[r["db"]][r["q"]] = r["sql"].lower()
    k = collections.Counter()
    for db in sorted(sq):
        try:
            d = load_database(db); ts = [t for t in TR.triggers(d) if t["name"].startswith(("all or one kind", "top one or top few"))]
        except Exception:
            continue
        qs = sorted(sq[db]); rng.shuffle(qs)
        for t in ts:
            n = collections.Counter()
            for q in qs:
                sql = sq[db][q]; toks = set(re.findall(r"[a-z_][a-z0-9_]*", sql))
                if t["name"] == "top one or top few":
                    if not TR.SUPER.search(q.lower()):
                        continue                                               # the wording cue is checked before the model anyway
                    y = 1 if re.search(r"limit\s+\d+", sql) or re.search(r"\b(max|min)\s*\(", sql) else 0
                else:
                    tb, col = t["elements"][0].lower(), t["elements"][1].split(".")[1].lower()
                    y = 1 if tb in toks and col in toks else 0
                if n[y] < (6 if t["name"] == "top one or top few" else 2):
                    n[y] += 1; k[fam(TD.text(t)), y] += 1; none.append([q, TD.text(t), y])
    rng.shuffle(pairs); rng.shuffle(none)
    json.dump(pairs, open(CACHE / f"{tag}_pairs.json", "w")); json.dump(none, open(CACHE / f"{tag}_none.json", "w"))
    print(len(pairs), "written pairs", collections.Counter(y for _, _, y in pairs), "|", len(none), "other rows", collections.Counter(y for _, _, y in none), "| from reference SQL", dict(k))
    [print("  ", x) for x in pairs[:3] + none[:5]]


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
