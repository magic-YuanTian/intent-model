"""Execution check of ambiguity sites (no LLM, no model): are the readings of a site distinguishable on the database?

A site is only a real ambiguity on a database if its readings give different results there.  For each site whose
readings can be executed we run one probe per reading and compare:
  element sites (column readings)   same table: rows where the two columns differ; other tables: the value lists
  count rows of A or distinct B     differs iff some B occurs in more than one row of A
  every P or Q through T (scope)    differs iff T links at least two P and two Q; the collective reading is EMPTY
                                    when no Q is linked to all P and no P to all Q
Outcome per site: different | same (indistinguishable here) | empty (a reading never returns anything) | unchecked.
    python site_verify.py run            # all databases with built groups + the AMBROSIA scope / attachment test databases
"""
import collections, json, pickle, sqlite3, sys
import triggers as TR, verify3 as V3
from base_intents import load_database
from vector_index import CACHE

OUT = CACHE / "site_verify.json"


def q(con, sql):
    return con.execute(sql).fetchall()


def ident(x):
    return '"' + x.replace('"', '""') + '"'


def columns_check(con, db, members):
    """members: table.column readings.  -> (outcome, detail)"""
    cols = [m.split(".", 1) for m in members]
    if any(len(c) != 2 or m not in db.columns for c, m in zip(cols, members)):
        return "unchecked", "not columns"
    vals = {}
    for (t, c), m in zip(cols, members):
        vals[m] = sorted(repr(v[0]) for v in q(con, f"SELECT {ident(c)} FROM {ident(t)} WHERE {ident(c)} IS NOT NULL AND {ident(c)} != ''"))
    if any(not v for v in vals.values()):
        return "empty", [m for m, v in vals.items() if not v]
    same = []
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            (ta, ca), (tb, cb) = a.split(".", 1), b.split(".", 1)
            if ta == tb:
                eq = q(con, f"SELECT COUNT(*) FROM {ident(ta)} WHERE {ident(ca)} IS NOT {ident(cb)}")[0][0] == 0
            else:
                eq = vals[a] == vals[b]
            if eq:
                same.append([a, b])
    n = len(members) * (len(members) - 1) // 2
    return ("same" if len(same) == n else "partly same" if same else "different"), same


def fk_between(db, a, b):
    """(column of a, column of b) of the key between two tables.  Declared keys first: db.foreign_keys also holds joins
    inferred from the data, which can pair unrelated id columns (fixed 2026-12-02; earlier results used any pair)."""
    if not hasattr(db, "_declared"):
        db._declared = TR._fk_pairs(db)
    for child, parent in db._declared:
        for x, y in ((child, parent), (parent, child)):
            if x.split(".")[0] == a and y.split(".")[0] == b:
                return x.split(".", 1)[1], y.split(".", 1)[1]
    for fk in db.foreign_keys:
        x, y = sorted(fk)
        for child, parent in ((x, y), (y, x)):
            if child.split(".")[0] == a and parent.split(".")[0] == b:
                return child.split(".", 1)[1], parent.split(".", 1)[1]
    return None


def check(con, db, s):
    try:
        n = s.get("name", "")
        if s["kind"] in ("columns", "E") and s["members"] and all("." in m for m in s["members"]) and not n.startswith("join path"):
            return columns_check(con, db, s["members"])
        if s.get("path"):                                                                    # the same structures over a chain of keys
            tc = lambda k: (ident(k.split(".", 1)[0]), ident(k.split(".", 1)[1]))
            if s.get("slot") == "aggregate":                                                  # rows of the first table or distinct last ones
                path = s["path"]; frm = tc(path[0][0])[0]
                for a, b in path[:-1]:
                    frm += f" JOIN {tc(b)[0]} ON {'.'.join(tc(a))} = {'.'.join(tc(b))}"
                last = ".".join(tc(path[-1][0]))
                r, d = q(con, f"SELECT COUNT({last}), COUNT(DISTINCT {last}) FROM {frm}")[0]
                return ("empty", "no rows") if r == 0 else ("same" if r == d else "different", f"{r} rows, {d} distinct")
            (ax, _), (ay, by), rest = s["path"][0], s["path"][1], s["path"][2:]             # junction -> x, junction -> y, y -> ... -> r
            frm = f"{tc(ax)[0]} JOIN {tc(by)[0]} ON {'.'.join(tc(ay))} = {'.'.join(tc(by))}"
            for a, b in rest[:-1]:
                frm += f" JOIN {tc(b)[0]} ON {'.'.join(tc(a))} = {'.'.join(tc(b))}"
            last = ".".join(tc(rest[-1][0]))
            hit = q(con, f"SELECT 1 FROM {frm} GROUP BY {'.'.join(tc(ax))} HAVING COUNT(DISTINCT {last}) > 1 LIMIT 1")
            return ("different" if hit else "empty"), "one is linked to two or more" if hit else "none is linked to two"
        if s.get("slot") == "aggregate" and " - " in n and len(s["members"]) == 2:          # rows of A or distinct B
            a, b = s["members"]
            fk = fk_between(db, a, b)
            if not fk:
                return "unchecked", "no key"
            r, d = q(con, f"SELECT COUNT({ident(fk[0])}), COUNT(DISTINCT {ident(fk[0])}) FROM {ident(a)}")[0]
            return ("empty", "no rows") if r == 0 else ("same" if r == d else "different", f"{r} rows, {d} distinct")
        if n.startswith("every ") and len(s["members"]) == 3:                               # scope
            p, qq, t = s["members"]
            fp, fq = fk_between(db, t, p), fk_between(db, t, qq)
            if not fp or not fq:
                return "unchecked", "no key"
            cp, cq = ident(fp[0]), ident(fq[0])
            np_, nq = q(con, f"SELECT COUNT(DISTINCT {cp}), COUNT(DISTINCT {cq}) FROM {ident(t)}")[0]
            if np_ < 2 or nq < 2:
                return "same", f"{np_} x {nq}"
            allp = q(con, f"SELECT COUNT(*) FROM (SELECT {cq} FROM {ident(t)} GROUP BY {cq} HAVING COUNT(DISTINCT {cp}) = {np_})")[0][0]
            allq = q(con, f"SELECT COUNT(*) FROM (SELECT {cp} FROM {ident(t)} GROUP BY {cp} HAVING COUNT(DISTINCT {cq}) = {nq})")[0][0]
            return ("different" if allp or allq else "empty"), f"common to all: {allp} / {allq}"
        if n.startswith("several named ") and len(s["members"]) == 3:                       # related to all named / to at least one
            p, qq, t = s["members"]
            fp, fq = fk_between(db, t, p), fk_between(db, t, qq)
            if not fp or not fq:
                return "unchecked", "no key"
            cp, cq = ident(fp[0]), ident(fq[0])
            two = q(con, f"SELECT (SELECT COUNT(*) FROM (SELECT 1 FROM {ident(t)} GROUP BY {cq} HAVING COUNT(DISTINCT {cp}) > 1)), "
                         f"(SELECT COUNT(*) FROM (SELECT 1 FROM {ident(t)} GROUP BY {cp} HAVING COUNT(DISTINCT {cq}) > 1))")[0]
            return ("different" if two[0] or two[1] else "empty"), f"linked to two or more: {two[0]} / {two[1]}"
        if n.startswith("cut-off on the number of ") and len(s["members"]) == 2:           # fixed number / top few
            a, b = s["members"]
            fk = fk_between(db, a, b)
            if not fk:
                return "unchecked", "no key"
            k = q(con, f"SELECT COUNT(DISTINCT c) FROM (SELECT COUNT(*) c FROM {ident(a)} WHERE {ident(fk[0])} IS NOT NULL GROUP BY {ident(fk[0])})")[0][0]
            return ("different" if k > 1 else "same" if k == 1 else "empty"), f"{k} distinct counts"
        if n.startswith("cut-off on ") and len(s["members"]) == 1 and s["members"][0] in db.columns:
            t, c = s["members"][0].split(".", 1)
            k = q(con, f"SELECT COUNT(DISTINCT {ident(c)}) FROM {ident(t)}")[0][0]
            return ("different" if k > 1 else "same" if k == 1 else "empty"), f"{k} distinct values"
        if n.startswith("kinds of ") and s["members"][0] in db.columns:                     # A and B that <condition>
            t, c = s["members"][0].split(".", 1)
            others = [x.name for x in db.columns.values() if x.table == t and x.name != c]
            k = q(con, f"SELECT COUNT(DISTINCT {ident(c)}) FROM {ident(t)}")[0][0]
            if k < 2:
                return "same", f"{k} kinds"
            # some condition on another column must hold for one kind and fail for a row of another kind
            for o in others:
                if q(con, f"SELECT COUNT(DISTINCT {ident(o)}) FROM {ident(t)}")[0][0] > 1:
                    return "different", f"{k} kinds, condition column {o}"
            return "same", "no column to put a condition on"
        if n.startswith("condition on ") and all(m in db.columns for m in s["members"]):
            k = [q(con, f"SELECT COUNT(DISTINCT {ident(m.split('.', 1)[1])}) FROM {ident(m.split('.', 1)[0])}")[0][0] for m in s["members"]]
            return ("different" if sum(x > 1 for x in k) >= 2 else "empty" if min(k) == 0 else "same"), f"distinct values {k}"
        if n.startswith("two named values in "):
            t = s["members"][0]
            cols = [x for x in db.columns.values() if x.table == t]
            keys = {x.split(".", 1)[1] for fk in db.foreign_keys for x in fk if x.split(".")[0] == t}
            groups = [x.name for x in cols if x.name in keys] or [x.name for x in cols if 2 <= (x.n_distinct or 0) < (x.n_rows or 0)]
            for g in groups:
                for x in cols:
                    if x.name != g and q(con, f"SELECT 1 FROM {ident(t)} GROUP BY {ident(g)} HAVING COUNT(DISTINCT {ident(x.name)}) > 1 LIMIT 1"):
                        return "different", f"one {g} has two values of {x.name}"
            return "empty", "no thing has rows with two values"
        if n.startswith("best group in ") and all(m in db.columns for m in s["members"]):
            t = s["members"][0].split(".", 1)[0]
            cols = [x for x in db.columns.values() if x.table == t]
            groups = [x.name for x in cols if 2 <= (x.n_distinct or 0) < (x.n_rows or 0) and x.key not in s["members"]]
            if not groups:
                return "same", "no column with repeated values to group by"
            for g in groups:
                for m in s["members"]:
                    c = ident(m.split(".", 1)[1])
                    top = q(con, f"SELECT {ident(g)} FROM {ident(t)} GROUP BY {ident(g)} ORDER BY SUM({c}) DESC LIMIT 1")
                    row = q(con, f"SELECT {ident(g)} FROM {ident(t)} ORDER BY {c} DESC LIMIT 1")
                    if top and row and top[0] != row[0]:
                        return "different", f"by {g}: largest total {top[0][0]!r}, largest row {row[0][0]!r}"
            return "same", "largest total and largest row always fall in the same group"
        if n.startswith("stored ") and s["members"][0] in db.columns:                      # read it / compute it
            t, c = s["members"][0].split(".", 1)
            rest = s["members"][1:]
            cands = []                                                                      # (child table, fk in child, parent key, expression)
            for r in rest:
                ct, dc = (r.split(".", 1) + [None])[:2] if "." in r else (r, None)
                fk = fk_between(db, ct, t)
                if fk:
                    cands += [(ct, fk, e) for e in (["COUNT(*)"] if dc is None else [f"SUM({ident(dc)})", f"AVG({ident(dc)})", f"MAX({ident(dc)})", "COUNT(*)"])]
            if not cands:
                return "unchecked", "no key to the detail rows"
            for ct, fk, e in cands:
                diff, tot = q(con, f"SELECT SUM(CASE WHEN ABS(COALESCE(p.{ident(c)}, 0) - COALESCE(d.v, 0)) > 1e-6 THEN 1 ELSE 0 END), COUNT(*) FROM {ident(t)} p "
                                   f"LEFT JOIN (SELECT {ident(fk[0])} k, {e} v FROM {ident(ct)} GROUP BY {ident(fk[0])}) d ON d.k = p.{ident(fk[1])}")[0]
                if tot and not diff:
                    return "same", f"equals {e} over {ct} for all {tot} rows"
            return "different", "stored value differs from every aggregate tried"
        return "unchecked", "no probe for this type"
    except sqlite3.Error as e:
        return "unchecked", f"sql error: {str(e)[:60]}"


def sites(name, db):
    out = []
    if (CACHE / f"groups_verify3_{name}.json").exists():
        for g in V3.judged(name):
            out.append(dict(source="group", kind=g["kind"], name=g.get("word") or "", members=g["members"], strength=g.get("strength")))
    for t in TR.triggers(db):
        out.append(dict(source="rule", kind=t["kind"], slot=t["slot"], name=t["name"], members=t["elements"], **({"path": t["path"]} if t.get("path") else {})))
    return out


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
            res[name] = [dict(s, outcome=o, detail=d) for s in sites(name, db) for o, d in [check(con, db, s)]]
            con.close()
        except Exception as e:
            print("skip", name, repr(e)[:100], flush=True)
        if i % 50 == 0:
            print(i, len(names), flush=True)
    json.dump(res, open(OUT, "w"))
    print(len(res), "databases,", sum(len(v) for v in res.values()), "sites")


def typ(s):
    if s["source"] == "group":
        return "E word group (LLM)"
    n = s["name"]
    return ("E same word in several tables" if n.startswith('"') else "E join path" if n == "join path" else "O scope (every ...)" if n.startswith("every ")
            else "O rows or distinct" if s.get("slot") == "aggregate" and " - " in n else "O related to all / any named" if n.startswith("several named")
            else "X cut-off" if n.startswith("cut-off") else "O attachment (kinds of / condition on)" if n.startswith(("kinds of", "condition on"))
            else "O both values / either" if n.startswith("two named") else "O best group" if n.startswith("best group") else "O stored / computed" if n.startswith("stored")
            else "O and / or" if n.startswith("conditions joined") else f"{s['kind']} other")


def report():
    res = json.load(open(OUT))
    src = lambda n: "AMBROSIA" if n.startswith("amb__") else "AmbiQT variant" if "__" in n else "Spider"
    for S in ("Spider", "AmbiQT variant", "AMBROSIA"):
        dbs = [n for n in res if src(n) == S]
        c = collections.defaultdict(collections.Counter)
        for n in dbs:
            for s in res[n]:
                c[typ(s)][s["outcome"]] += 1
        print(f"\n{S}: {len(dbs)} databases, {sum(sum(v.values()) for v in c.values())} sites ({sum(sum(v.values()) for v in c.values()) / max(len(dbs), 1):.0f} per database)")
        for k in sorted(c):
            v = c[k]; n = sum(v.values()); ch = n - v["unchecked"]
            print(f"  {k:38s} n {n:5d} checked {ch:5d} | different {v['different']:5d}  partly same {v['partly same']:4d}  same {v['same']:4d}  empty {v['empty']:4d}")


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    report()
