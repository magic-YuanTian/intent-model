"""Exclusive groups with probe queries: one representation and one admission test for every group.

An exclusive group is one decision of a query that the database leaves open.  Its members are written as PROBE QUERIES:
the same query with only that decision changed.  The group is admitted when the probes return different results
(the definition of ambiguity: different readings, different results).  Whatever proposed the group (a schema rule, an LLM
word group), the test is the same: run the members and compare.

A proposer may give several probe sets (different values filled in); the group is admitted when one set separates all members.
Outcome:  different            every pair of members differs and none is empty
          different, one empty every pair differs, but a member returns nothing
          partly same          some pairs differ
          same                 no probe set separates any pair
          unchecked            no probe could be written (or SQL error)

    python group_probes.py run          # all databases -> .cache/group_probes.json (groups with outcome and probes)
    python group_probes.py compare      # against the earlier hand-written checks (.cache/site_verify.json)
    python group_probes.py report
"""
import collections, json, re, sqlite3, sys
import site_verify as SV, triggers as TR, verify3 as V3
from base_intents import load_database
from vector_index import CACHE

OUT = CACHE / "group_probes.json"
I = SV.ident
LIMIT = 5000


def lit(v):
    if v is None:
        return "NULL"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    return "'" + str(v).replace("'", "''") + "'"


def groups(name, db):
    """Every group of the database in one format: source, kind, name, members (schema elements), readings, path."""
    out = []
    if (CACHE / f"groups_verify3_{name}.json").exists():
        for g in V3.judged(name):
            out.append(dict(source="llm word group", kind=g["kind"], slot="any", name=g.get("word") or "", members=g["members"], readings=list(g["members"])))
    for t in TR.triggers(db):
        out.append(dict(source="schema rule", kind=t["kind"], slot=t["slot"], name=t["name"], members=t["elements"], readings=t["readings"], path=t.get("path")))
    return out


# ---------------------------------------------------------------- proposers of probe sets: group -> [[sql per member], ...]

def _col(m):
    t, c = m.split(".", 1)
    return I(t), I(c)


def p_element(con, db, g):
    ms = g["members"]
    if all(m in db.columns for m in ms):
        tabs = {m.split(".", 1)[0] for m in ms}
        if len(tabs) == 1:                                     # same table: the two columns row by row
            return [[f"SELECT rowid, {_col(m)[1]} FROM {_col(m)[0]}" for m in ms]]
        return [[f"SELECT {_col(m)[1]} FROM {_col(m)[0]} WHERE {_col(m)[1]} IS NOT NULL AND {_col(m)[1]} != ''" for m in ms]]
    if all(m in db.tables for m in ms):
        return [[f"SELECT * FROM {I(m)}" for m in ms]]
    return []


def p_join(con, db, g):
    links = [re.match(r"link through (\S+) = (\S+)$", r) for r in g["readings"]]
    if not all(links) or len(links) < 2:
        return []
    out = []
    for m in links:
        (ta, ca), (tb, cb) = _col(m.group(1)), _col(m.group(2))
        out.append(f"SELECT a.rowid, b.rowid FROM {ta} a JOIN {tb} b ON a.{ca} = b.{cb}")
    return [out]


def _chain(path):
    """FROM clause joining along [(child column, parent column), ...] up to the last child; and the last key column."""
    frm = _col(path[0][0])[0]
    for a, b in path[:-1]:
        frm += f" JOIN {_col(b)[0]} ON {'.'.join(_col(a))} = {'.'.join(_col(b))}"
    return frm, ".".join(_col(path[-1][0]))


def p_count(con, db, g):
    a, b = g["members"]
    if b in db.columns:                                        # rows of the table, or the distinct values of one of its columns
        t, c = _col(b)
        return [[f"SELECT COUNT({c}) FROM {t}", f"SELECT COUNT(DISTINCT {c}) FROM {t}"]]
    if g.get("path"):
        frm, last = _chain(g["path"])
    else:
        fk = SV.fk_between(db, a, b)
        if not fk:
            return []
        frm, last = I(a), I(fk[0])
    return [[f"SELECT COUNT({last}) FROM {frm}", f"SELECT COUNT(DISTINCT {last}) FROM {frm}"]]


def _junction(db, g):
    """(FROM clause, column of the first thing, column of the second thing) for a group over a linking table."""
    p, qq, t = g["members"]
    if g.get("path"):                                          # path: junction -> second thing, junction -> y, y -> ... -> first thing
        (ax, _), (ay, by), rest = g["path"][0], g["path"][1], g["path"][2:]
        frm = f"{_col(ax)[0]} JOIN {_col(by)[0]} ON {'.'.join(_col(ay))} = {'.'.join(_col(by))}"
        for a, b in rest[:-1]:
            frm += f" JOIN {_col(b)[0]} ON {'.'.join(_col(a))} = {'.'.join(_col(b))}"
        return frm, ".".join(_col(rest[-1][0])), ".".join(_col(ax))
    fp, fq = SV.fk_between(db, t, p), SV.fk_between(db, t, qq)
    if not fp or not fq:
        return None
    return I(t), I(fp[0]), I(fq[0])


def p_scope(con, db, g):
    j = _junction(db, g)
    if not j:
        return []
    frm, cp, cq = j
    sets = []
    for x, y in ((cp, cq), (cq, cp)):                          # the y of every x: of any x, or common to all x
        sets.append([f"SELECT DISTINCT {y} FROM {frm} WHERE {x} IS NOT NULL AND {y} IS NOT NULL",
                     f"SELECT {y} FROM {frm} WHERE {x} IS NOT NULL AND {y} IS NOT NULL GROUP BY {y} HAVING COUNT(DISTINCT {x}) = (SELECT COUNT(DISTINCT {x}) FROM {frm})"])
    return sets


def p_named(con, db, g):
    j = _junction(db, g)
    if not j:
        return []
    frm, cp, cq = j
    sets = []
    for x, y in ((cp, cq), (cq, cp)):                          # the y linked to both named x, or to either
        pair = SV.q(con, f"SELECT a.v, b.v FROM (SELECT {x} v, {y} k FROM {frm}) a JOIN (SELECT {x} v, {y} k FROM {frm}) b ON a.k = b.k AND a.v < b.v LIMIT 1") \
            or [tuple(r[0] for r in SV.q(con, f"SELECT DISTINCT {x} FROM {frm} WHERE {x} IS NOT NULL LIMIT 2"))]
        if pair and len(pair[0]) == 2:
            a, b = map(lit, pair[0])
            sets.append([f"SELECT {y} FROM {frm} WHERE {x} = {a} INTERSECT SELECT {y} FROM {frm} WHERE {x} = {b}",
                         f"SELECT {y} FROM {frm} WHERE {x} IN ({a}, {b})"])
    return sets


def _cut(frm, expr, group=None):
    """Two cut-offs on one ordered quantity: from the middle distinct value up, or only the top value."""
    if group:                                                  # the quantity is a count per group
        base = f"(SELECT {group} k, COUNT(*) v FROM {frm} WHERE {group} IS NOT NULL GROUP BY {group})"
    else:
        base = f"(SELECT rowid k, {expr} v FROM {frm} WHERE {expr} IS NOT NULL)"
    mid = f"(SELECT v FROM (SELECT DISTINCT v FROM {base}) ORDER BY v LIMIT 1 OFFSET (SELECT COUNT(DISTINCT v) / 2 FROM {base}))"
    return [[f"SELECT k FROM {base} WHERE v >= {mid}", f"SELECT k FROM {base} WHERE v = (SELECT MAX(v) FROM {base})"]]


def p_cutoff(con, db, g):
    n, ms = g["name"], g["members"]
    if n.startswith("cut-off on the number of "):
        fk = SV.fk_between(db, ms[0], ms[1])
        return _cut(I(ms[0]), None, I(fk[0])) if fk else []
    if n.startswith("cut-off on the time between dates of ") and len(ms) >= 2 and all(m in db.columns for m in ms[:2]):
        (t, a), (_, b) = _col(ms[0]), _col(ms[1])
        return _cut(t, f"ABS(julianday({b}) - julianday({a}))")
    if len(ms) == 1 and ms[0] in db.columns:
        t, c = _col(ms[0])
        return _cut(t, c)
    return []


def p_kinds(con, db, g):
    """ "A and B that <condition>": the condition on B only, or on both.  Values are chosen so that an A row fails the condition."""
    if g["members"][0] not in db.columns:
        return []
    t, c = _col(g["members"][0]); tn = g["members"][0].split(".", 1)[0]
    sets = []
    for o in [x.name for x in db.columns.values() if x.table == tn and I(x.name) != c][:6]:
        o = I(o)
        r = SV.q(con, f"SELECT a.{c}, b.{c}, b.{o} FROM {t} a JOIN {t} b ON a.{c} != b.{c} AND a.{o} != b.{o} LIMIT 1")
        if r:
            a, b, v = map(lit, r[0])
            sets.append([f"SELECT rowid FROM {t} WHERE {c} = {a} OR ({c} = {b} AND {o} = {v})",
                         f"SELECT rowid FROM {t} WHERE {c} IN ({a}, {b}) AND {o} = {v}"])
    if not sets:                                               # no row of another kind fails any condition: fill in any values
        r = SV.q(con, f"SELECT DISTINCT {c} FROM {t} WHERE {c} IS NOT NULL LIMIT 2")
        if len(r) == 2:
            a, b = lit(r[0][0]), lit(r[1][0])
            sets.append([f"SELECT rowid FROM {t} WHERE {c} = {a} OR {c} = {b}", f"SELECT rowid FROM {t} WHERE {c} IN ({a}, {b})"])
    return sets


def p_condition(con, db, g):
    """The same attribute in several tables: "A and B that <condition>" with A and B being rows of two tables."""
    ms = [m for m in g["members"] if m in db.columns]
    if len(ms) < 2:
        return []
    sets = []
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            (ta, ca), (tb, cb) = _col(a), _col(b)
            r = SV.q(con, f"SELECT y.{cb} FROM {tb} y WHERE y.{cb} IS NOT NULL AND EXISTS (SELECT 1 FROM {ta} x WHERE x.{ca} != y.{cb}) LIMIT 1") \
                or SV.q(con, f"SELECT {cb} FROM {tb} WHERE {cb} IS NOT NULL LIMIT 1")
            if r:
                v = lit(r[0][0])
                sets.append([f"SELECT 'a', rowid FROM {ta} UNION ALL SELECT 'b', rowid FROM {tb} WHERE {cb} = {v}",
                             f"SELECT 'a', rowid FROM {ta} WHERE {ca} = {v} UNION ALL SELECT 'b', rowid FROM {tb} WHERE {cb} = {v}"])
    return sets


def p_two_values(con, db, g):
    tn = g["members"][0]; t = I(tn)
    cols = [x for x in db.columns.values() if x.table == tn]
    keys = {a.split(".", 1)[1] for a, _ in TR._fk_pairs(db) if a.split(".")[0] == tn}      # the things the rows belong to
    things = [x.name for x in cols if x.name in keys] or [x.name for x in cols if 2 <= (x.n_distinct or 0) < (x.n_rows or 0)]
    sets, spare = [], []
    for k in things[:4]:
        for x in [x.name for x in cols if x.name != k][:6]:
            k_, x_ = I(k), I(x)
            two = lambda a, b: [f"SELECT {k_} FROM {t} WHERE {x_} = {lit(a)} INTERSECT SELECT {k_} FROM {t} WHERE {x_} = {lit(b)}",
                                f"SELECT {k_} FROM {t} WHERE {x_} IN ({lit(a)}, {lit(b)})"]
            r = SV.q(con, f"SELECT a.{x_}, b.{x_} FROM {t} a JOIN {t} b ON a.{k_} = b.{k_} AND a.{x_} < b.{x_} LIMIT 1")
            if r:
                sets.append(two(*r[0]))
            elif not spare:
                r = SV.q(con, f"SELECT DISTINCT {x_} FROM {t} WHERE {x_} IS NOT NULL LIMIT 2")
                if len(r) == 2:
                    spare.append(two(r[0][0], r[1][0]))
    return sets or spare or None                               # None: no thing here has several rows, the decision does not arise


def p_best(con, db, g):
    ms = [m for m in g["members"] if m in db.columns]
    if not ms:
        return []
    tn = ms[0].split(".", 1)[0]; t = I(tn)
    by = [x.name for x in db.columns.values() if x.table == tn and 2 <= (x.n_distinct or 0) < (x.n_rows or 0) and x.key not in ms]
    if not by:
        return None                                            # nothing to group by
    return [[f"SELECT {I(k)} FROM {t} GROUP BY {I(k)} ORDER BY SUM({_col(m)[1]}) DESC LIMIT 1", f"SELECT {I(k)} FROM {t} ORDER BY {_col(m)[1]} DESC LIMIT 1"]
            for k in by[:4] for m in ms[:4]]


def p_latest(con, db, g):
    (t, k), (_, d) = _col(g["members"][0]), _col(g["members"][1])
    return [[f"SELECT {k}, rowid FROM {t} WHERE {k} IS NOT NULL AND {d} IS NOT NULL ORDER BY 1, 2",
             f"SELECT x.{k}, x.rowid FROM {t} x JOIN (SELECT {k} k, MAX({d}) m FROM {t} WHERE {d} IS NOT NULL GROUP BY {k}) y ON x.{k} = y.k AND x.{d} = y.m ORDER BY 1, 2"]]


def p_pooled(con, db, g):
    ms = g["members"]; t = _col(ms[0])[0]; by = _col(ms[-1])[1]
    return [[f"SELECT ROUND(AVG({_col(m)[1]}), 4) FROM {t} WHERE {by} IS NOT NULL",
             f"SELECT ROUND(AVG(a), 4) FROM (SELECT AVG({_col(m)[1]}) a FROM {t} WHERE {by} IS NOT NULL GROUP BY {by})"] for m in ms[:-1]]


def p_stored(con, db, g):
    """Read the stored number, or compute it.  The computation is not known, so every usual aggregate is a candidate:
    the group is "same" when ONE of them reproduces the stored number for every row (marked by the key 'any_same')."""
    if g["members"][0] not in db.columns:
        return []
    t, c = _col(g["members"][0]); tn = g["members"][0].split(".", 1)[0]
    sets = []
    for r in g["members"][1:]:
        ct, dc = (r.split(".", 1) + [None])[:2] if "." in r else (r, None)
        fk = SV.fk_between(db, ct, tn)
        if not fk:
            continue
        for e in (["COUNT(*)"] if dc is None else [f"SUM({I(dc)})", f"AVG({I(dc)})", f"MAX({I(dc)})", "COUNT(*)"]):
            sets.append([f"SELECT {I(fk[1])}, ROUND(COALESCE({c}, 0), 4) FROM {t}",
                         f"SELECT p.{I(fk[1])}, ROUND(COALESCE(d.v, 0), 4) FROM {t} p LEFT JOIN (SELECT {I(fk[0])} k, {e} v FROM {I(ct)} GROUP BY {I(fk[0])}) d ON d.k = p.{I(fk[1])}"])
    return sets


def p_times(con, db, g):
    """A unit value as stored, or times the quantity next to it: the totals differ when some quantity is not 1."""
    (t, u), (_, q) = _col(g["members"][0]), _col(g["members"][1])
    return [[f"SELECT ROUND(SUM({u}), 4) FROM {t}", f"SELECT ROUND(SUM({u} * {q}), 4) FROM {t}"]]


def proposer(g):
    n, k = g["name"], g["kind"]
    if " alone or times " in n:
        return p_times
    if n == "join path":
        return p_join
    if g["source"] != "schema rule" or n.startswith('"'):
        return p_element
    if n.startswith("every "):
        return p_scope
    if n.startswith("several named "):
        return p_named
    if n.startswith("cut-off on "):
        return p_cutoff
    if n.startswith("kinds of "):
        return p_kinds
    if n.startswith("condition on "):
        return p_condition
    if n.startswith("two named values in "):
        return p_two_values
    if n.startswith("best group in "):
        return p_best
    if n.startswith("stored "):
        return p_stored
    if n.startswith("latest or all rows of "):
        return p_latest
    if n.startswith("pooled or per group average in "):
        return p_pooled
    if g.get("slot") == "aggregate" and " - " in n and len(g["members"]) == 2:
        return p_count
    return None


# ---------------------------------------------------------------- the one test

def run_probe(con, sql):
    return sorted(map(repr, con.execute(f"SELECT * FROM ({sql}) LIMIT {LIMIT}").fetchall()))


def judge(results):
    """results: one result list per member -> outcome of this probe set."""
    n = len(results); same = sum(results[i] == results[j] for i in range(n) for j in range(i + 1, n)); pairs = n * (n - 1) // 2
    if same == pairs:
        return "same"
    if same:
        return "partly same"
    return "different" if all(results) else "different, one empty"


ORDER = ["different", "different, one empty", "partly same", "same"]


def verify(con, db, g):
    """-> (outcome, probes of the deciding probe set)"""
    f = proposer(g)
    if f is None:
        return "unchecked", []
    try:
        sets = f(con, db, g)
    except (sqlite3.Error, ValueError, KeyError, IndexError, TypeError) as e:
        return "unchecked", [f"error: {type(e).__name__} {str(e)[:60]}"]
    if sets is None:                                           # the proposer found that the decision does not arise on this database
        return "same", []
    best = None
    for s in sets:
        try:
            o = judge([run_probe(con, x) for x in s])
        except sqlite3.Error:
            continue
        if f is p_stored and o == "same":                      # one aggregate reproduces the stored number
            return "same", s
        if best is None or ORDER.index(o) < ORDER.index(best[0]):
            best = (o, s)
        if o == "different" and f is not p_stored:
            break
    return best if best else ("unchecked", [])


def typ(g):
    return "E word group (LLM)" if g["source"] != "schema rule" else SV.typ(dict(g, source="rule"))


def run():
    import baseline_llm2 as B2
    names = sorted(p.name[len("groups_verify3_"):-5] for p in CACHE.glob("groups_verify3_*.json"))
    names += sorted({db for _, db, _, _ in B2.items("amb")} - set(names))
    res = {}
    for i, name in enumerate(names):
        try:
            db = load_database(name)
            con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True)
            con.text_factory = lambda b: b.decode("utf-8", "replace")
            res[name] = [dict(g, outcome=o, probes=p) for g in groups(name, db) for o, p in [verify(con, db, g)]]
            con.close()
        except Exception as e:
            print("skip", name, repr(e)[:100], flush=True)
        if i % 50 == 0:
            print(i, len(names), flush=True)
    json.dump(res, open(OUT, "w"))
    print(len(res), "databases,", sum(len(v) for v in res.values()), "groups")


def _src(n):
    return "BIRD" if n.startswith("bird__") else "AMBROSIA" if n.startswith("amb__") else "AmbiQT variant" if "__" in n else "Spider"


def report():
    res = json.load(open(OUT))
    for S in ("Spider", "AmbiQT variant", "AMBROSIA"):
        dbs = [n for n in res if _src(n) == S]; c = collections.Counter(); n = 0
        for d in dbs:
            for g in res[d]:
                c[typ(g), g["outcome"]] += 1; c["all", g["outcome"]] += 1; n += 1
        print(f"\n{S}: {len(dbs)} databases, {n / max(len(dbs), 1):.1f} groups per database")
        print(f"  {'type':40s} {'n':>6s} " + " ".join(f"{o[:14]:>14s}" for o in ORDER + ["unchecked"]))
        for t in ["all"] + sorted({t for t, _ in c} - {"all"}):
            tot = sum(c[t, o] for o in ORDER + ["unchecked"])
            print(f"  {t:40s} {tot:6d} " + " ".join(f"{100 * c[t, o] / tot:13.0f}%" for o in ORDER + ["unchecked"]))


def compare():
    """Outcome of the earlier hand-written checks against the probe test, group by group."""
    old = json.load(open(SV.OUT)); new = json.load(open(OUT)); c = collections.Counter(); ex = collections.defaultdict(list)
    for d in new:
        o = {(s["name"], tuple(s["members"])): s["outcome"] for s in old.get(d, [])}
        for g in new[d]:
            k = (g["name"], tuple(g["members"]))
            if k in o:
                c[o[k], g["outcome"]] += 1
                if len(ex[o[k], g["outcome"]]) < 3:
                    ex[o[k], g["outcome"]].append((d, g["name"], g["probes"][:2]))
    olds = sorted({a for a, _ in c}); news = ORDER + ["unchecked"]
    print(f"{'earlier check':16s} " + " ".join(f"{o[:16]:>16s}" for o in news))
    for a in olds:
        print(f"{a:16s} " + " ".join(f"{c[a, b]:16d}" for b in news))
    return ex


PASS = ("different", "different, one empty", "partly same")


def merge(gs):
    """Groups of one database (with outcome and probes) -> without duplicates.  Members are compared as probe queries:
    equal probe sets are one group (the cue names are joined, the entry with most schema members is kept);
    a group whose probes are contained in those of another group with the same cue name is dropped.
    Groups under different cue words that only overlap stay separate: the word decides which members are live."""
    by = collections.OrderedDict(); out = []
    for g in gs:
        k = frozenset(g["probes"]) if len(g.get("probes") or []) >= 2 else None
        if k is None:
            out.append(dict(g, cues=[g["name"]])); continue
        by.setdefault(k, []).append(g)
    kept = []
    for k, same in by.items():
        best = max(same, key=lambda g: len(g["members"]))
        kept.append((k, dict(best, cues=list(dict.fromkeys(g["name"] for g in same)), source=" + ".join(sorted({g["source"] for g in same})))))
    for k, g in kept:
        if not any(k < k2 and set(g["cues"]) & set(g2["cues"]) for k2, g2 in kept):
            out.append(g)
    return out


def merged():
    res = json.load(open(OUT))
    print(f"{'':16s} {'groups/db':>10s} {'merged':>8s} {'removed':>8s} | {'passing/db':>10s} {'merged':>8s} {'removed':>8s} | {'distinct probe queries/db':>26s}")
    for S in ("Spider", "AmbiQT variant", "AMBROSIA"):
        dbs = [n for n in res if _src(n) == S]; a = b = pa = pb = q = 0
        for d in dbs:
            m = merge(res[d]); a += len(res[d]); b += len(m)
            p = [g for g in res[d] if g["outcome"] in PASS]; pm = [g for g in m if g["outcome"] in PASS]; pa += len(p); pb += len(pm)
            q += len({x for g in pm for x in g["probes"]})
        n = len(dbs)
        print(f"{S:16s} {a / n:10.1f} {b / n:8.1f} {100 * (a - b) / a:7.1f}% | {pa / n:10.1f} {pb / n:8.1f} {100 * (pa - pb) / pa:7.1f}% | {q / n:26.1f}")


if __name__ == "__main__":
    {"run": run, "report": report, "compare": compare, "merged": merged}[sys.argv[1]]()
