"""Intent components of a database as SQL fragments (no LLM): what a query can be built from, each with one meaning.

    element   a column or a table                      SELECT t.c FROM t
    join      one foreign-key link                     a JOIN b ON a.x = b.y
    path      one way to connect two tables            a chain of joins (up to 3 links)
Two tables connected in more than one way form an exclusive group: each path is a different meaning
(flights joined to airports as the place of departure or as the destination).

    python components.py <database>
"""
import itertools, sys
from collections import defaultdict


def joins(db):
    out = []
    for fk in sorted(db.foreign_keys, key=sorted):
        a, b = sorted(fk)
        ta, tb = a.split(".")[0], b.split(".")[0]
        if ta != tb:
            out.append(dict(kind="join", tables=(ta, tb), on=(a, b), sql=f"{ta} JOIN {tb} ON {a} = {b}"))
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
    return " ; ".join(j["sql"] for j in p)


def join_groups(db):
    """Exclusive groups of kind join: two tables, several paths."""
    out = []
    for (a, b), ps in sorted(paths(db).items()):
        short = min(len(p) for p in ps); ps = [p for p in ps if len(p) <= short + 1]      # a detour of more than one extra link is not a reading
        if len(ps) > 1:
            out.append(dict(kind="E", slot="join", name=f"how {a} is linked to {b}", elements=[a, b], readings=[path_sql(p) for p in ps]))
    return out


def components(db):
    el = [dict(kind="element", name=t, sql=f"SELECT * FROM {t}") for t in db.tables]
    el += [dict(kind="element", name=c, sql=f"SELECT {c} FROM {c.split('.')[0]}") for c in sorted(db.columns)]
    return el + joins(db)


if __name__ == "__main__":
    from base_intents import load_database
    db = load_database(sys.argv[1]); C = components(db); G = join_groups(db)
    print(sys.argv[1], "|", sum(c["kind"] == "element" for c in C), "elements,", sum(c["kind"] == "join" for c in C), "joins,", len(G), "pairs of tables linked in several ways")
    for c in C:
        if c["kind"] == "join": print("   join:", c["sql"])
    for g in G[:8]:
        print("   group:", g["name"]); [print("        ", r) for r in g["readings"]]
