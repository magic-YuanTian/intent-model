"""Structural triggers for every ambiguity kind of TAXONOMY.md (no LLM).

A trigger is a place in the database where a question can have two exclusive readings:
    dict(kind="E|O|X", slot=..., name=..., elements=[...], readings=[text, text, ...])
Element triggers that need word knowledge (several columns or tables under one everyday word) come from
groups.space(); everything here is read off the schema: foreign keys, column names and types.

    python triggers.py <db>          # list the triggers of a database
"""
import collections, functools, sqlite3
import re, itertools, os, re, sys
from base_intents import load_database
from canon import column_classes

SUMMARY = re.compile(r"(^|_)(total|sum|avg|average|mean)(_|$)|(^|_)(num|number|count)_of_|_count$|^count_|^n_")
DATE = re.compile(r"date|time|year|month|day")


def _fk_pairs(db):
    """(child column, parent column) for every DECLARED foreign key (joins inferred from the data are not
    reliable enough to count as structure)."""
    from base_intents import find_meta
    meta, _ = find_meta(db.name)
    names = [None] + [f"{meta['table_names_original'][t]}.{c}".lower() for t, c in meta["column_names_original"][1:]]
    out = list(dict.fromkeys((names[a], names[b]) for a, b in meta["foreign_keys"]            # a key may be declared twice
                             if names[a] in db.columns and names[b] in db.columns))
    if os.environ.get("FK_BY_NAME", "1") == "1":
        # an undeclared join counts only when the names say so too: the child column is named after the parent
        # table (flights.airline -> airlines.uid) and the parent column identifies its rows
        stem = lambda w: re.sub(r"(_?id|s)$", "", w.lower())
        linked = {frozenset((a.split(".")[0], b.split(".")[0])) for a, b in out}
        for fk in sorted(map(sorted, db.foreign_keys)):
            if len(fk) != 2 or fk[0] not in db.columns or fk[1] not in db.columns:
                continue
            for c, q in (fk, fk[::-1]):
                ct, cn = c.split("."); qt = q.split(".")[0]
                qc = db.columns[q]
                unique = getattr(qc, "n_rows", 0) > 1 and getattr(qc, "n_distinct", 0) == getattr(qc, "n_rows", 0)
                if ct != qt and len(stem(qt)) >= 4 and stem(cn) == stem(qt) and unique and frozenset((ct, qt)) not in linked:
                    out.append((c, q)); linked.add(frozenset((ct, qt)))
    if GAPS():
        out += [l for l in gap_links(db) if frozenset((l[0].split(".")[0], l[1].split(".")[0])) not in {frozenset((a.split(".")[0], b.split(".")[0])) for a, b in out}]
    return out


GAPS = lambda: int(os.environ.get("TRIG_GAPS", "0"))          # 1: rules added after the BIRD coverage check (2026-12-02); 2: also the empty grid cells (2026-12-06); 0: the groups G10 was trained on
IDLIKE = re.compile(r"(id|code|key|no)$")
NAMELIKE = re.compile(r"(name|title)$")


def _sql(db, q):
    import sqlite3
    if not hasattr(db, "_con"):
        db._con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True)
    try:
        return db._con.execute(q).fetchone()
    except sqlite3.Error:
        return None


def _distinct(db, c):
    """exact number of distinct values (the loader stops counting at 5000)"""
    if getattr(c, "n_distinct", 0) < 5000:
        return getattr(c, "n_distinct", 0)
    if not hasattr(c, "_nd"):
        r = _sql(db, f'SELECT COUNT(DISTINCT "{c.name}") FROM "{c.table}"'); c._nd = r[0] if r else 0
    return c._nd


def gap_links(db):
    """Undeclared keys: the same identifier column name in two tables, unique in one (the parent), repeated or partial in the
    other, and at least 95% of the child's values exist in the parent.  The data confirms the link, the name proposes it."""
    if hasattr(db, "_gap_links"):
        return db._gap_links
    out = []; by = collections.defaultdict(list)
    for c in db.columns.values():
        if IDLIKE.search(c.name.lower()) and not c.table.startswith("sqlite_"):
            by[c.name.lower()].append(c)
    for name, cs in by.items():
        ps = [c for c in cs if getattr(c, "n_rows", 0) > 1 and _distinct(db, c) == c.n_rows]
        for p_ in ps:
            for c in cs:
                if c.table == p_.table or c in ps and (c.n_rows >= p_.n_rows or len(IDLIKE.sub("", name).strip("_")) < 3):
                    continue                                    # two primary keys that both happen to be called "id" are not a link
                r = _sql(db, f'SELECT COUNT(*), SUM(v IN (SELECT "{p_.name}" FROM "{p_.table}")) FROM (SELECT DISTINCT "{c.name}" v FROM "{c.table}" WHERE "{c.name}" IS NOT NULL LIMIT 3000)')
                if r and r[0] and (r[1] or 0) >= 0.95 * r[0]:
                    out.append((c.key, p_.key))
    db._gap_links = out
    return out


def gap_triggers(db, fks, keys):
    T = lambda k: k.split(".")[0]; out = []
    for t in db.tables:
        if t.startswith("sqlite_"):
            continue
        cols = [c for c in db.columns.values() if c.table == t]
        rows_ = max([getattr(c, "n_rows", 0) for c in cols] + [1])
        if rows_ < 3:
            continue
        rep = lambda c: 2 <= _distinct(db, c) <= 0.7 * rows_                                   # several rows share a value
        up = [db.columns[a] for a, b in fks if T(a) == t and T(b) != t and a in db.columns]    # columns pointing to another table
        idc = [c for c in cols if IDLIKE.search(c.name.lower()) and c not in up and rep(c)]
        # O / aggregate: rows of the table, or the distinct things named in one of its own columns
        named = [c for c in cols if (NAMELIKE.search(c.name.lower()) or c in idc) and rep(c)]
        cat = [c for c in cols if not (c.numeric or getattr(c, "data_numeric", False)) and c not in named and c not in up and 2 <= _distinct(db, c) <= min(50, 0.7 * rows_)]
        for c in sorted(named, key=lambda c: -_distinct(db, c))[:2]:      # category columns were tried too: 2 of 12 judged real, dropped
            out.append(dict(kind="O", slot="aggregate", name=f"{t} - {c.key}", elements=[t, c.key],
                            readings=[f"count or average over the rows of {t}", f"over distinct {c.key}"]))
        owner = sorted([c for c in up if rep(c)], key=lambda c: -_distinct(db, c))            # one thing of another table has several rows here
        dates = [c for c in cols if DATE.search(c.name.lower()) and c not in owner and any(re.search(r"(19|20)\d\d", str(v)) for v in (c.samples or []))]
        # O / filter: a table that keeps several dated rows per thing: its latest row, or all of them
        if owner and dates and len(cols) >= 3:
            out.append(dict(kind="O", slot="filter", name=f"latest or all rows of {t} per {owner[0].key}", elements=[owner[0].key, dates[0].key],
                            readings=["only the most recent row of each one", "every row of each one (any of them, or their average)"]))
        # O / aggregate: an average over the rows pooled, or of each group's own value
        isnum = lambda c: (c.numeric or getattr(c, "data_numeric", False)) and c.key not in keys and not IDLIKE.search(c.name.lower())
        qty = [c for c in cols if isnum(c) and not DATE.search(c.name.lower()) and not NONQTY.search(c.name.lower())]
        grp = owner + idc + [c for c in cols if c not in owner and c not in qty and 2 <= _distinct(db, c) <= min(1000, 0.5 * rows_)]
        if qty and grp:
            out.append(dict(kind="O", slot="aggregate", name=f"pooled or per group average in {t}", elements=[c.key for c in qty[:4]] + [grp[0].key],
                            readings=["the average over all rows pooled", "the average of each group's own average or total"]))
    # O / aggregate: a stored count (name ends in count) next to the rows it counts
    link = collections.defaultdict(set)
    for a, b in fks:
        link[T(b)].add(T(a))
    for c in db.columns.values():
        n = c.name.lower()
        if (c.numeric or getattr(c, "data_numeric", False)) and n.endswith("count") and not n.endswith(("account", "discount")) and c.key not in keys and link[c.table]:
            out.append(dict(kind="O", slot="aggregate", name=f"stored {c.key}", elements=[c.key] + sorted(link[c.table]),
                            readings=[f"read {c.key}", f"compute it from the rows of {', '.join(sorted(link[c.table]))}"]))
    return out


FLAG = {"0", "1", "0.0", "1.0", "y", "n", "yes", "no", "t", "f", "true", "false"}
COORD = re.compile(r"\b(and|or|both|as well as|along with|plus|together with)\b|,|&")


NONQTY = re.compile(r"phone|zip|post|code|number|(^|_)(no|num|nr)($|_)|rank|year|pick|position|order|seq|version|level|grade|lat|lon")
GENERIC = {"total", "count", "number", "amount", "value", "average", "detail", "other", "code", "name", "date", "type"}


SUPER = re.compile(r"\b(most|least|fewest|top|best|worst|highest|lowest|largest|smallest|biggest|longest|shortest|oldest|youngest|newest|latest|earliest|\w{3,}est)\b")


def grid_triggers(db, fks, keys):
    """Two cells of the grid (part of the query x kind) that had no group at all (RECIPE 2026-12-06).
    row filter x E   a table whose rows fall into a few kinds by a category column: all rows, or the rows of one kind
    output x X       a superlative: the single top one, or the top few"""
    T = lambda k: k.split(".")[0]; out = []; up = {a for a, b in fks}
    for t in db.tables:
        if t.startswith("sqlite_"):
            continue
        cols = [c for c in db.columns.values() if c.table == t]; rows_ = max([getattr(c, "n_rows", 0) for c in cols] + [1]); cat = []
        for c in cols:
            vals = [str(v).strip() for v in (c.samples or []) if str(v).strip()]
            if c.numeric or getattr(c, "data_numeric", False) or c.key in keys or c.key in up or IDLIKE.search(c.name.lower()) or NAMELIKE.search(c.name.lower()) or DATE.search(c.name.lower()):
                continue
            if not vals or {v.lower() for v in vals} <= FLAG or any(len(v) > 30 for v in vals) or rows_ < 10:
                continue
            if 2 <= _distinct(db, c) <= 8:
                cat.append(c)
        for c in sorted(cat, key=lambda c: _distinct(db, c))[:2]:
            v = sorted({str(v).strip() for v in c.samples if str(v).strip()})[:3]
            out.append(dict(kind="E", slot="filter", name=f"all or one kind of {t} by {c.name}", elements=[t, c.key],
                            readings=[f"every row of {t}, whatever its {c.name}", f"only the rows of one {c.name}, such as {' or '.join(v)}"]))
    out.append(dict(kind="X", slot="output", name="top one or top few", elements=[], readings=["only the single top one", "the top few"]))
    return out


STORED = re.compile(r"(^|_)(total|sum|balance|avg|average)(_|$)")
UNIT = re.compile(r"price|cost|fee|charge|wage|(^|_)rate($|_)")
QTY = re.compile(r"quantity|qty|(^|_)(units?|hours|nights|copies|pieces|items)($|_)")


def stored_triggers(db, fks, keys):
    """Stored or computed, SQL pattern: SELECT a stored column, or an expression over other columns or rows (TRIG_STORED=1).
    aggregate  a stored total (name has total / sum / balance / average) in a table whose rows have detail rows with a quantity
    row        a unit value next to a quantity in one table: the value as stored, or value times quantity"""
    T = lambda k: k.split(".")[0]; out = []
    isnum = lambda c: (c.numeric or getattr(c, "data_numeric", False)) and c.key not in keys and not IDLIKE.search(c.name.lower())
    child = collections.defaultdict(set)
    for a, b in fks:
        child[T(b)].add(T(a))
    by = collections.defaultdict(list)
    for c in db.columns.values():
        if isnum(c) and not DATE.search(c.name.lower()) and not NONQTY.search(c.name.lower()):
            by[c.table].append(c)
    have = set()
    for t, cols in by.items():
        for c in cols:
            if not STORED.search(c.name.lower()) or c.name.lower().endswith("count"):
                continue
            for ct in sorted(child[t]):
                det = [d for d in by.get(ct, []) if not STORED.search(d.name.lower())]
                near = [d for d in det if shared_part(d.name, c.name, 4)] or (det if len(det) == 1 else [])
                for d in near[:1]:
                    if (c.key, d.key) not in have:
                        have.add((c.key, d.key))
                        out.append(dict(kind="O", slot="aggregate", name=f"stored {c.key}", elements=[c.key, d.key],
                                        readings=[f"read {c.key}", f"compute it from {d.key} over the rows of {ct}"]))
        unit = [c for c in cols if UNIT.search(c.name.lower()) and not STORED.search(c.name.lower())]
        qty = [c for c in cols if QTY.search(c.name.lower())]
        for u in unit[:2]:
            for q in qty[:1]:
                if u is not q:
                    out.append(dict(kind="O", slot="aggregate", name=f"{u.key} alone or times {q.key}", elements=[u.key, q.key],
                                    readings=[f"{u.key} as stored, for one unit", f"{u.key} times {q.key}"]))
    return out


def shared_part(x: str, y: str, n: int = 5) -> bool:
    """Two column names share a word-like part of at least n letters that is not a generic word."""
    x, y = x.lower(), y.lower()
    for i in range(len(x) - n + 1):
        for j in range(len(x), i + n - 1, -1):
            w = x[i:j]
            if w in y and w.isalpha() and not any(w in g or g in w for g in GENERIC):
                return True
    return False


def cue_present(t: dict, question: str) -> bool:
    """A trigger can only make a question ambiguous if the question has the wording the ambiguity needs.
    Attachment ("A and B that <condition>": last one only, or both) needs two coordinated things."""
    if t["name"].startswith("kinds of") or t["name"].startswith("condition on"):
        return bool(COORD.search(question.lower()))
    if t["name"].startswith("two named values"):
        return bool(re.search(r"\b(and|or|both)\b|&", question.lower()))
    if t["name"] == "top one or top few":
        return bool(SUPER.search(question.lower()))
    if t["name"] == "conditions joined by and with or":
        q = question.lower()
        return bool(re.search(r"\band\b", q) and re.search(r"\bor\b", q))
    return True


@functools.lru_cache(None)
def _both_ways(path: str, t: str, a: str, b: str) -> bool:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True); con.text_factory = lambda x: x.decode("utf-8", "replace")
    n = lambda x, y: con.execute(f'SELECT MAX(n) FROM (SELECT COUNT(DISTINCT "{y}") n FROM "{t}" WHERE "{x}" IS NOT NULL GROUP BY "{x}")').fetchone()[0] or 0
    try:
        return n(a, b) >= 2 and n(b, a) >= 2
    except sqlite3.Error:
        return True
    finally:
        con.close()


def linked_both_ways(db, p: str, q: str, t: str) -> bool:
    """Data condition of the two rules over a linking table t between p and q ("each one or common to all", "all or any of
    the named"): some p must be linked to two q and some q to two p.  When every p has one q (a concert has one city and
    one country), "the q common to all p" is not a reading anyone can mean, and the rule only produces false alarms
    (AMBROSIA dev F1 73.7 -> 76.1, 2026-12-08).  TRIG_M2M=0 gives the earlier behaviour (structure only)."""
    if os.environ.get("TRIG_M2M", "1") != "1":
        return True
    import site_verify as SV
    fp, fq = SV.fk_between(db, t, p), SV.fk_between(db, t, q)
    return True if not fp or not fq else _both_ways(str(db.path), t, fp[0], fq[0])


@functools.lru_cache(None)
def _stale(name: str) -> frozenset:
    from base_intents import load_database
    db = load_database(name); out = set()
    for tr in triggers(db, all_links=True):
        if tr["name"].startswith(("every ", "several named ")) and len(tr["elements"]) == 3 and not linked_both_ways(db, *tr["elements"]):
            out.add(tr["name"])
    return frozenset(out)


def current(f: dict) -> list[dict]:
    """The rule groups of stored features that the rules still propose (features cached before a rule got a data condition)."""
    if os.environ.get("TRIG_M2M", "1") != "1" or not any(t["name"].startswith(("every ", "several named ")) for t in f["triggers"]):
        return f["triggers"]
    bad = _stale(f["db"])
    return [t for t in f["triggers"] if t["name"] not in bad]


def many_to_many(p: str, q: str, t: str) -> list[dict]:
    """Two different ambiguities on a many-to-many relation, each with one pair of readings:
    quantifier scope ("every X ...") and conjunction ("A and B ...")."""
    return [dict(kind="O", slot="group", name=f"every {p} or {q}, through {t}", elements=[p, q, t],
                 readings=[f"each one separately with its own: every {p} with its {q}, or every {q} with its {p}",
                           f"only what all of them have in common: the {q} common to all {p}, or the {p} common to all {q}"]),
            dict(kind="O", slot="filter", name=f"several named {p} or {q}, through {t}", elements=[p, q, t],
                 readings=["related to all of the named ones", "related to at least one of the named ones"])]


def triggers(db, all_links: bool = False) -> list[dict]:
    import cross
    out = []
    T = lambda k: k.split(".")[0]
    fks = _fk_pairs(db)
    keys = {k for fk in fks for k in fk}
    # E / join: two foreign keys between the same two tables
    by = collections.defaultdict(list)
    for a, b in fks:
        by[frozenset((T(a), T(b)))].append((a, b))
    for tabs, links in by.items():
        if len(links) >= 2 and len(tabs) == 2:
            out.append(dict(kind="E", slot="join", name="join path", elements=sorted({c for l in links for c in l}),
                            readings=[f"link through {a} = {b}" for a, b in links]))
    # E / cross-table columns, and O / shared attribute on the same elements
    import related
    cands = cross.candidates(db)
    have = {tuple(g["members"]) for g in cands}
    cands += [dict(members=g["members"], phrases=[g["word"]]) for g in related.load(db.name) if tuple(g["members"]) not in have and os.environ.get("RELATED", "1") == "1"]
    for g in cands:
        w = g["phrases"][0]
        out.append(dict(kind="E", slot="any", name=f'"{w}" in several tables', elements=g["members"],
                        readings=[f"{m}" for m in g["members"]]))
        out.append(dict(kind="O", slot="filter", name=f'condition on "{w}" over several tables', elements=g["members"],
                        readings=["the condition applies to the last-mentioned table only", "the condition applies to every mentioned table"]))
    # O / attachment over categories: "A and B that <condition>" where A and B are kinds of one table
    parents = {T(b) for a, b in fks}
    cats = collections.defaultdict(list)
    for c in db.columns.values():
        if c.numeric or c.key in keys or c.table.startswith("sqlite_") or not getattr(c, "values", None):
            continue
        n, rows_ = len(c.values), max(getattr(c, "n_rows", 0), 1)
        repeated = 2 <= n <= 30 and n <= 0.7 * rows_                      # a category column
        lookup = c.table in parents and 2 <= rows_ <= 50 and n == rows_   # the name column of a small lookup table
        if repeated or lookup:
            cats[c.table].append((n, c.key, dict(kind="O", slot="filter", name=f"kinds of {c.table} by {c.name}", elements=[c.key],
                            readings=["a condition after 'A and B' applies to the last-named kind only",
                                      "the condition applies to both named kinds"])))
    for t_, cs in cats.items():                                           # per table: the two coarsest category columns
        out += [d for _, _, d in sorted(cs, key=lambda x: x[:2])[:2]]
    junctions = []
    # O / many-to-many: a table that links two entity tables
    link = collections.defaultdict(set)
    for a, b in fks:
        link[T(a)].add(T(b)); link[T(b)].add(T(a))
    for t in db.tables:
        if t.startswith("sqlite_"):
            continue
        ps = sorted({T(b) for a, b in fks if T(a) == t and T(b) != t})        # tables this one points to
        cols = [c for c in db.columns.values() if c.table == t]
        own = [c for c in cols if c.key not in keys]
        if len(ps) >= 2 and len(own) <= max(2, len(cols) // 2):          # mostly keys: a junction table
            for p, q in itertools.combinations(ps, 2):
                if os.environ.get("TRIG_SPLIT", "1") != "1":             # first version (kept for old data): one trigger, three readings
                    out.append(dict(kind="O", slot="group", name=f"{p} - {q} through {t}", elements=[p, q, t],
                                    readings=[f"for each {p}, its own {q}", f"the {q} shared by all (or by both named) {p}", f"the {q} of any of the named {p}"]))
                    continue
                if all_links or linked_both_ways(db, p, q, t):
                    out += many_to_many(p, q, t)
                    junctions.append((p, q, t))
    # O / one-to-many: counting or averaging across a join
    for a, b in fks:
        if T(a) != T(b):
            out.append(dict(kind="O", slot="aggregate", name=f"{T(a)} - {T(b)}", elements=[T(a), T(b)],
                            readings=[f"count or average over the rows of {T(a)}", f"over distinct {T(b)}"]))
    # --- the same two structures over a longer chain of keys (off by default: sites of the trained model are unchanged)
    if os.environ.get("TRIG_PATH", "0") == "1":
        up = collections.defaultdict(dict)                                # table -> {table it points to: (child column, parent column)}
        for a, b in fks:
            if T(a) != T(b):
                up[T(a)].setdefault(T(b), (a, b))

        def above(t, steps):
            """Tables reached from t by following 1..steps keys upwards: {table: [(child column, parent column), ...]}."""
            found, frontier = {}, [(t, [])]
            for _ in range(steps):
                nxt = []
                for x, path in frontier:
                    for r, lk in up[x].items():
                        if r != t and r not in found:
                            found[r] = path + [lk]; nxt.append((r, path + [lk]))
                frontier = nxt
            return found
        for t in db.tables:                                               # counting rows of t, or the distinct things two or three keys away
            for r, path in above(t, 3).items():
                if len(path) >= 2:
                    out.append(dict(kind="O", slot="aggregate", name=f"{t} - {r}", elements=[t, r], path=path,
                                    readings=[f"count or average over the rows of {t}", f"over distinct {r}"]))
        for p, q, t in junctions:                                         # "the P with A and B", A and B being things one side points to
            for x, y in ((p, q), (q, p)):
                for r, path in above(y, 2).items():
                    if r != x and r != t:
                        out.append(dict(kind="O", slot="filter", name=f"several named {r} or {x}, through {t}", elements=[r, x, t],
                                        path=[up[t][x], up[t][y]] + path,
                                        readings=["related to all of the named ones", "related to at least one of the named ones"]))
    # O / stored summary next to detail rows
    for c in db.columns.values():
        if c.numeric and c.key not in keys and SUMMARY.search(c.name.lower()) and link[c.table]:
            out.append(dict(kind="O", slot="aggregate", name=f"stored {c.key}", elements=[c.key] + sorted(link[c.table]),
                            readings=[f"read {c.key}", f"compute it from the rows of {', '.join(sorted(link[c.table]))}"]))
    # --- structures added after the coverage check (site_coverage.py): each is one site per table or per relation
    child = collections.defaultdict(set)                                  # table -> tables it points to
    for a_, b_ in fks:
        if T(a_) != T(b_):
            child[T(a_)].add(T(b_))
    isnum = lambda c: (c.numeric or getattr(c, "data_numeric", False)) and c.key not in keys and not c.name.lower().endswith("id")
    for t in db.tables:
        if t.startswith("sqlite_"):
            continue
        cols = [c for c in db.columns.values() if c.table == t and c.key not in keys]
        rows_ = max([getattr(c, "n_rows", 0) for c in cols] + [1])
        cat = [c for c in cols if not isnum(c) and 2 <= getattr(c, "n_distinct", 0) and (getattr(c, "n_distinct", 0) <= 0.7 * rows_ or rows_ <= 4)]
        nums = [c for c in cols if isnum(c) and not DATE.search(c.name.lower())]   # a year is not a quantity to total
        many = bool(child[t]) or bool(cat)                                # several rows of t can belong to one thing
        # O / filter: two named values of one attribute across the rows of one thing
        if (child[t] or len(cat) >= 2) and cols and not (len(child[t]) >= 2 and len(cols) <= 2):   # junction tables have their own trigger
            out.append(dict(kind="O", slot="filter", name=f"two named values in {t}", elements=[t] + sorted(child[t]),
                            readings=["the same one has rows with both named values", "rows with either named value"]))
        # O / aggregate: a superlative over groups of rows
        if many and nums:
            out.append(dict(kind="O", slot="aggregate", name=f"best group in {t}", elements=[c.key for c in nums],
                            readings=["the group with the largest total or average over its rows", "the group of the single row with the largest value"]))
        # O / aggregate: a quantity asked for one thing that has several rows: each row's value, or their total / average
        qty = [c for c in nums if not NONQTY.search(c.name.lower())]     # phone numbers, ranks and years are not totalled
        if many and qty and os.environ.get("TRIG_NEW", "0") == "1":       # off: the model trained with it (tag H) was not adopted
            out.append(dict(kind="O", slot="aggregate", name=f"each or total in {t}", elements=[c.key for c in qty],
                            readings=["the value of each row listed", "the total over the rows", "the average over the rows"]))
        # X / extent on a derived quantity: the time between two dates of one row
        dates = [c for c in cols if DATE.search(c.name.lower()) and any(re.search(r"(19|20)\d\d", str(v)) for v in (c.samples or []))]
        if len(dates) >= 2:
            out.append(dict(kind="X", slot="filter", name=f"cut-off on the time between dates of {t}", elements=[c.key for c in dates],
                            readings=["a duration beyond a fixed threshold", "the top few by duration"]))
    # X / extent on a derived quantity: how many rows of the child one parent has
    for (ct, pt) in sorted({(T(a_), T(b_)) for a_, b_ in fks if T(a_) != T(b_)}):
        out.append(dict(kind="X", slot="filter", name=f"cut-off on the number of {ct} per {pt}", elements=[ct, pt],
                        readings=["more than a fixed number", "the top few by number"]))
    # O / aggregate: a stored number next to detail rows that carry the same quantity (found by a shared name part)
    have = {t_["name"] for t_ in out}
    for c in db.columns.values():
        if not isnum(c) or f"stored {c.key}" in have:
            continue
        for d in db.columns.values():
            if d.table != c.table and isnum(d) and c.table in child[d.table] and shared_part(c.name, d.name):
                out.append(dict(kind="O", slot="aggregate", name=f"stored {c.key}", elements=[c.key, d.key],
                                readings=[f"read {c.key}", f"compute it from the rows of {d.table}"]))
                break
    # O / filter: three conditions joined by both "and" and "or" (no structure needed: one site per database)
    out.append(dict(kind="O", slot="filter", name="conditions joined by and with or", elements=[],
                    readings=["A and (B or C)", "(A and B) or C"]))
    # X / extent: ordered columns a gradable word can cut
    for c in db.columns.values():
        if c.key in keys or c.table.startswith("sqlite_") or c.name.lower().endswith("id"):   # identifiers are not quantities
            continue
        vals = {str(v).strip().lower() for v in (c.samples or [])}
        if vals and vals <= FLAG:                                         # yes/no flags have no cut-off
            continue
        if getattr(c, "n_distinct", 3) <= 2 and getattr(c, "n_rows", 0) > 4:   # two values over many rows: a flag too
            continue
        dated = DATE.search(c.name.lower()) and any(re.search(r"(19|20)\d\d", str(v)) for v in (c.samples or []))
        number = c.numeric or getattr(c, "data_numeric", False)           # numbers are sometimes stored as text
        if number or dated:                                               # text dates need a year to be ordered
            out.append(dict(kind="X", slot="filter", name=f"cut-off on {c.key}", elements=[c.key],
                            readings=[f"{c.key} beyond a fixed threshold", f"the top or latest few by {c.key}"]))
    if GAPS():
        out += gap_triggers(db, fks, keys)
    if GAPS() >= 2:
        out += grid_triggers(db, fks, keys)
    if os.environ.get("TRIG_STORED") == "1":
        out += stored_triggers(db, fks, keys)
    seen = set()                                                          # two foreign keys can give the same site twice
    out = [t for t in out if not ((k := (t['kind'], t['slot'], t['name'])) in seen or seen.add(k))]
    return out


if __name__ == "__main__":
    d = load_database(sys.argv[1])
    ts = triggers(d)
    print(collections.Counter((t["kind"], t["slot"]) for t in ts))
    for t in ts:
        print(f"{t['kind']} {t['slot']:9s} {t['name']:45s} {t['readings']}")
