"""Intent components of a database as SQL fragments (no LLM): what a query can be built from, each with one meaning.

    element   a column or a table                      SELECT t.c FROM t
    join      one foreign-key link                     a JOIN b ON a.x = b.y
    path      one way to connect two tables            a chain of joins (up to 3 links)
Two tables connected in more than one way form an exclusive group: each path is a different meaning
(flights joined to airports as the place of departure or as the destination).

    python components.py <database>
"""
import itertools, re, sys
from collections import defaultdict


Q = lambda key: ".".join('"%s"' % p for p in key.split("."))             # quoted identifier; :a :b :v :n :k are values the question supplies
T = lambda key: key.split(".")[0]


def joins(db):
    out = []
    import triggers as TR
    for a, b in TR._fk_pairs(db):                    # declared keys, plus undeclared ones only when the names agree (not every value overlap)
        ta, tb = a.split(".")[0], b.split(".")[0]
        if ta != tb:
            out.append(dict(kind="join", tables=(ta, tb), on=(a, b), sql=f"{Q(ta)} JOIN {Q(tb)} ON {Q(a)} = {Q(b)}"))
    return out


def paths(db, max_links=3):
    """{(table, table): [path]}; a path is a list of joins. Simple paths only."""
    J = joins(db); adj = defaultdict(list)
    for j in J:
        adj[j["tables"][0]].append((j["tables"][1], j)); adj[j["tables"][1]].append((j["tables"][0], j))
    out = defaultdict(list)
    def walk(start, t, seen, used):
        for nxt, j in adj[t]:
            if nxt in seen or len(used) >= max_links: continue
            p = used + [j]
            if start < nxt: out[(start, nxt)].append(p)
            walk(start, nxt, seen | {nxt}, p)
    for t in db.tables:
        walk(t, t, {t}, [])
    return out


def path_sql(p):
    """One path as a FROM clause: the first join, then each further link adds the table that is not there yet."""
    have = set(p[0]["tables"]); out = f"SELECT * FROM {p[0]['sql']}"
    for j in p[1:]:
        new = next((t for t in j["tables"] if t not in have), j["tables"][1]); have.add(new)
        out += f" JOIN {Q(new)} ON {Q(j['on'][0])} = {Q(j['on'][1])}"
    return out


def join_groups(db):
    """Exclusive groups of kind join: two tables, several paths."""
    out = []
    for (a, b), ps in sorted(paths(db).items()):
        short = min(len(p) for p in ps); ps = [p for p in ps if len(p) <= short + 1]      # a detour of more than one extra link is not a reading
        if len(ps) > 1 and max(len(p) for p in ps) > 1:                                    # two direct links are the rule group "join path" already
            out.append(dict(kind="E", slot="join", name=f"how {a} is linked to {b}", elements=[a, b], readings=[path_sql(p) for p in ps]))
    return out


def components(db):
    el = [dict(kind="element", name=t, sql=f"SELECT * FROM {t}") for t in db.tables]
    el += [dict(kind="element", name=c, sql=f"SELECT {c} FROM {c.split('.')[0]}") for c in sorted(db.columns)]
    return el + joins(db)




# ---------------------------------------------------------------- readings of every exclusive group as SQL templates


def _ctx(db):
    import triggers as TR
    fks = [(a, b) for a, b in TR._fk_pairs(db) if T(a) != T(b)]
    keys = {c for fk in fks for c in fk}
    cols = lambda t: [c for c in sorted(db.columns) if T(c) == t]
    link = lambda child, parent: next(((a, b) for a, b in fks if T(a) == child and T(b) == parent), None)
    return fks, keys, cols, link


def templates(db, g):
    """SQL templates of a group's readings, in the order of g["readings"] (None when the rule has no template yet)."""
    fks, keys, cols, link = _ctx(db); n, el = g["name"], g["elements"]
    owner = lambda t: next((Q(a) for a, b in fks if T(a) == t), "<thing>")            # what the rows of t belong to; <...> = not fixed by the rule
    if n == "join path":
        return [f"SELECT * FROM {Q(T(a))} JOIN {Q(T(b))} ON {Q(a)} = {Q(b)}" for a, b in (r.replace("link through ", "").split(" = ") for r in g["readings"])]
    if n.endswith("in several tables") or g.get("source") == "word":
        return [f"SELECT {Q(m)} FROM {Q(T(m))}" if "." in m else f"SELECT * FROM {Q(m)}" for m in el]
    if n.startswith("condition on"):
        m = [x for x in el if "." in x][:2]
        if len(m) < 2: return None
        a, b = m
        return [f"SELECT {Q(a)} FROM {Q(T(a))} UNION SELECT {Q(b)} FROM {Q(T(b))} WHERE {Q(b)} = :v",
                f"SELECT {Q(a)} FROM {Q(T(a))} WHERE {Q(a)} = :v UNION SELECT {Q(b)} FROM {Q(T(b))} WHERE {Q(b)} = :v"]
    if n.startswith("kinds of"):
        c = el[0]; t = T(c)
        return [f"SELECT * FROM {Q(t)} WHERE {Q(c)} = :a OR ({Q(c)} = :b AND <condition>)", f"SELECT * FROM {Q(t)} WHERE ({Q(c)} = :a OR {Q(c)} = :b) AND <condition>"]
    if n.startswith(("every ", "several named ")) and len(el) == 3:
        p, q, t = el; lp, lq = link(t, p), link(t, q)
        if not lp or not lq: return None
        if n.startswith("every "):
            return [f"SELECT {Q(lp[0])}, {Q(lq[0])} FROM {Q(t)}",
                    f"SELECT {Q(lq[0])} FROM {Q(t)} GROUP BY {Q(lq[0])} HAVING COUNT(DISTINCT {Q(lp[0])}) = (SELECT COUNT(*) FROM {Q(p)})"]
        return [f"SELECT {Q(lq[0])} FROM {Q(t)} WHERE {Q(lp[0])} IN (:a, :b) GROUP BY {Q(lq[0])} HAVING COUNT(DISTINCT {Q(lp[0])}) = 2",
                f"SELECT DISTINCT {Q(lq[0])} FROM {Q(t)} WHERE {Q(lp[0])} IN (:a, :b)"]
    if " alone or times " in n:
        u, q = el
        return [f"SELECT SUM({Q(u)}) FROM {Q(T(u))}", f"SELECT SUM({Q(u)} * {Q(q)}) FROM {Q(T(u))}"]
    if n.startswith("stored "):
        c = el[0]; d = el[1]
        if "." in d:                                                       # detail rows carry the same quantity
            lk = link(T(d), T(c)); grp = f" GROUP BY {Q(lk[0])}" if lk else ""
            return [f"SELECT {Q(c)} FROM {Q(T(c))}", f"SELECT SUM({Q(d)}) FROM {Q(T(d))}{grp}"]
        lk = link(d, T(c)); grp = f" GROUP BY {Q(lk[0])}" if lk else ""
        return [f"SELECT {Q(c)} FROM {Q(T(c))}", f"SELECT COUNT(*) FROM {Q(d)}{grp}"]
    if n.startswith("two named values in"):
        t = el[0]; g_ = owner(t)
        return [f"SELECT {g_} FROM {Q(t)} WHERE <column> IN (:a, :b) GROUP BY {g_} HAVING COUNT(DISTINCT <column>) = 2",
                f"SELECT DISTINCT {g_} FROM {Q(t)} WHERE <column> IN (:a, :b)"]
    if n.startswith("best group in"):
        c = el[0]; t = T(c); g_ = owner(t)
        return [f"SELECT {g_} FROM {Q(t)} GROUP BY {g_} ORDER BY SUM({Q(c)}) DESC LIMIT 1", f"SELECT {g_} FROM {Q(t)} ORDER BY {Q(c)} DESC LIMIT 1"]
    if n.startswith("each or total in"):
        c = el[0]; t = T(c)
        return [f"SELECT {Q(c)} FROM {Q(t)}", f"SELECT SUM({Q(c)}) FROM {Q(t)}", f"SELECT AVG({Q(c)}) FROM {Q(t)}"]
    if n.startswith("cut-off on the time between dates"):
        a, b = el[:2]; d = f"julianday({Q(b)}) - julianday({Q(a)})"
        return [f"SELECT * FROM {Q(T(a))} WHERE {d} > :n", f"SELECT * FROM {Q(T(a))} ORDER BY {d} DESC LIMIT :k"]
    if n.startswith("cut-off on the number of"):
        lk = link(el[0], el[1])
        if not lk: return None
        return [f"SELECT {Q(lk[0])} FROM {Q(el[0])} GROUP BY {Q(lk[0])} HAVING COUNT(*) > :n", f"SELECT {Q(lk[0])} FROM {Q(el[0])} GROUP BY {Q(lk[0])} ORDER BY COUNT(*) DESC LIMIT :k"]
    if n.startswith("cut-off on "):
        c = el[0]
        return [f"SELECT * FROM {Q(T(c))} WHERE {Q(c)} > :n", f"SELECT * FROM {Q(T(c))} ORDER BY {Q(c)} DESC LIMIT :k"]
    if n == "conditions joined by and with or":
        return ["SELECT * FROM <table> WHERE <A> AND (<B> OR <C>)", "SELECT * FROM <table> WHERE (<A> AND <B>) OR <C>"]
    if n == "top one or top few":
        return ["SELECT * FROM <table> ORDER BY <column> DESC LIMIT 1", "SELECT * FROM <table> ORDER BY <column> DESC LIMIT :k"]
    if n.startswith("latest or all rows of"):
        o, d = el; t = T(o)
        return [f"SELECT * FROM {Q(t)} AS x WHERE {Q(d.split('.')[1])} = (SELECT MAX({Q(d)}) FROM {Q(t)} WHERE {Q(o)} = x.{Q(o.split('.')[1])})", f"SELECT * FROM {Q(t)}"]
    if n.startswith("pooled or per group average in"):
        c, g_ = el[0], el[-1]; t = T(c)
        return [f"SELECT AVG({Q(c)}) FROM {Q(t)}", f"SELECT AVG(v) FROM (SELECT AVG({Q(c)}) AS v FROM {Q(t)} GROUP BY {Q(g_)})"]
    if n.startswith("all or one kind of"):
        t, c = el
        return [f"SELECT * FROM {Q(t)}", f"SELECT * FROM {Q(t)} WHERE {Q(c)} = :v"]
    if n.startswith("how ") and g["slot"] == "join":                      # join_groups(): the readings are SQL already
        return list(g["readings"])
    if g["slot"] == "aggregate" and len(el) == 2:                         # rows of a table, or the distinct things they point to / name
        t, x = el
        c = x if "." in x else (link(t, x) or [None])[0]
        return [f"SELECT COUNT(*) FROM {Q(t)}", f"SELECT COUNT(DISTINCT {Q(c)}) FROM {Q(t)}"] if c else None
    return None


CLAUSES = ("SELECT", "FROM", "WHERE", "GROUP BY", "HAVING", "ORDER BY", "LIMIT")
NAME = {"SELECT": "output", "FROM": "tables and joins", "WHERE": "row filter", "GROUP BY": "grouping", "HAVING": "group filter", "ORDER BY": "order", "LIMIT": "how many"}


def clauses(sql):
    """Top-level clauses of a template: {clause: text}; a UNION is kept whole under "union"."""
    depth, top = 0, ""
    for ch in sql:                                                         # blank out what is inside brackets
        depth += ch == "("; top += ch if depth == 0 else " "; depth -= ch == ")"
    if " UNION " in top:
        return {"union": sql}
    cut = sorted((m.start(), m.group(1)) for m in re.finditer(r"\b(" + "|".join(CLAUSES) + r")\b", top))
    return {k: sql[a + len(k):b].strip() for (a, k), (b, _) in zip(cut, cut[1:] + [(len(sql), "")])}


def difference(sqls):
    """The components in which the readings differ (clause by clause)."""
    C = [clauses(s) for s in sqls]
    if any("union" in c for c in C):
        return ["row filter"] if len(set(sqls)) > 1 else []
    return [NAME[k] for k in CLAUSES if len({c.get(k, "") for c in C}) > 1]


def model_text(t, sql, mode):
    """A rule group as the reading model sees it.  mode "sql": the readings as SQL templates; "both": each reading's text, then its template."""
    plain = [x.replace('"', "") for x in sql]
    r = plain if mode == "sql" else [f"{a} = {b}" for a, b in zip(t["readings"], plain)]
    return f"{t['kind']} {t['slot']}: {t['name']} ; readings: " + " | ".join(r)


def compiles(db, sql):
    import sqlite3
    if "<" in sql: return None                                             # a schema-free pattern
    con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True)
    try:
        con.execute("EXPLAIN " + re.sub(r":[a-z]\b", "1", sql)); return True
    except sqlite3.Error:
        return False
    finally:
        con.close()


def all_groups(db):
    """Every exclusive group of a database with SQL templates: rule groups, multi-path join groups, LLM word groups."""
    import os, json
    import triggers as TR
    from vector_index import CACHE
    out = [dict(g, source="rule") for g in TR.triggers(db)] + [dict(g, source="rule") for g in join_groups(db)]
    p = CACHE / f"groups_verify3_{db.name}.json"                          # word groups judged offline: {"a|b": {word, alternatives, ...}}
    for key, v in (json.load(open(p)) if p.exists() else {}).items():
        m = key.split("|")
        if all(x in db.columns or x in db.tables for x in m):
            out.append(dict(kind="E", slot="any", name=f'"{v.get("word", "")}": one word, several columns or tables', elements=m, readings=m, source="word"))
    for g in out:
        try:
            g["sql"] = templates(db, g)
        except Exception as e:
            g["sql"] = None; g["error"] = repr(e)
    return out


if __name__ == "__main__":
    from base_intents import load_database
    db = load_database(sys.argv[1]); C = components(db); G = all_groups(db)
    print(sys.argv[1], "|", sum(c["kind"] == "element" for c in C), "elements,", sum(c["kind"] == "join" for c in C), "joins,", len(G), "exclusive groups")
    seen = set()
    for g in G:
        k = re.sub(r'"[^"]*"|\b\S+\.\S+\b', "", g["name"])[:22]
        if k in seen or not g["sql"]: continue
        seen.add(k); print(f"\n   {g['name']}   [{g['kind']} / {g['slot']}; readings differ in: {', '.join(difference(g['sql']))}]")
        for r, s in zip(g["readings"], g["sql"]):
            print(f"      {str(r)[:70]}\n         {s}")
