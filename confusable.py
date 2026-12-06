"""Offline: which columns of a database can a user not tell apart by wording?

Two sources, both computed once per database:
  catalogue : share of catalogue questions on column c1 for which the LLM annotator
              (alternatives.py) gave a reading with c2 instead   -> rate(c1 -> c2)
  schema    : a stronger LLM reads each table and lists groups of interchangeable columns
              with a strength in [0, 1]

The result is a column-by-column strength matrix; an atom (role, c1) inherits the alternatives
(role, c2).
"""
from __future__ import annotations

import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from alternatives import annotate
from base_intents import Database, load_database
from canon import canonical, column_classes
from vector_index import CACHE, _json, chat

SCHEMA_MODEL = "gpt-5.4"

PROMPT = """A user asks questions about this database in plain English. The user CANNOT see the
schema: they do not know the table or column names.

Database: {db}
Table: {table}
Columns (name, type, sample values):
{columns}

List every group of columns of this table that such a user could not tell apart: if a question
mentions the concept in everyday words, either column of the group would be an equally reasonable
choice for the query writer. Typical cases: two columns whose names are synonyms, or that hold the
same kind of information. Do NOT group columns that an ordinary question would distinguish
(first name vs last name, source vs destination, minimum vs maximum, id vs name).
For each group give a strength between 0 and 1: the chance that a typical question about the
concept leaves the choice open.

Return JSON only: {{"groups": [{{"columns": ["col_a", "col_b"], "strength": 0.9, "why": "..."}}]}}
Return {{"groups": []}} if there is no such group."""


def schema_groups(db: Database) -> list[dict]:
    path = CACHE / f"confusable_{db.name}.json"
    if path.exists():
        return json.load(open(path))

    def one(table: str) -> list[dict]:
        cols = [c for c in db.columns.values() if c.table == table]
        lines = "\n".join(f"- {c.name} ({c.type}): {c.samples[:4]}" for c in cols)
        try:
            reply = chat(PROMPT.format(db=db.name, table=table, columns=lines), model=SCHEMA_MODEL,
                         max_tokens=4000)
            groups = _json(reply).get("groups", [])
        except Exception as e:
            print(f"  {table} failed: {type(e).__name__}", file=sys.stderr)
            return []
        out = []
        for g in groups:
            keys = [f"{table}.{str(c).lower()}" for c in g.get("columns", [])]
            keys = [k for k in keys if k in db.columns]
            if len(keys) >= 2:
                out.append({"columns": keys, "strength": float(g.get("strength", 0)), "why": g.get("why", "")})
        return out

    with ThreadPoolExecutor(8) as pool:
        groups = [g for gs in pool.map(one, db.tables) for g in gs]
    json.dump(groups, open(path, "w"), indent=1)
    return groups


CROSS_PROMPT = """A user asks questions about this database in plain English. The user CANNOT see the
schema: they do not know the table or column names.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Find the places where such a user's question could not tell two schema elements apart, across the
WHOLE database:
1. "tables": groups of tables that hold the same kind of rows, so a question about those rows could
   equally be answered from either table.
2. "columns": groups of columns IN DIFFERENT TABLES that hold the same information, so a question
   about that information could equally use either column (for example a column that is copied
   into a second table reachable by a join).
Do NOT list columns that only link two tables (keys), and do NOT list pairs that an ordinary
question would distinguish. For each group give a strength between 0 and 1: the chance that a
typical question about it leaves the choice open.

Return JSON only: {{"tables": [{{"tables": ["t1", "t2"], "strength": 0.9}}],
"columns": [{{"columns": ["t1.c", "t2.c"], "strength": 0.9}}]}}
Use empty lists if there is nothing."""

CROSS_MODEL = "gpt-5.4"


def cross_groups(db: Database) -> dict:
    """Look-alike tables, and look-alike columns in different tables (one LLM call per database)."""
    path = CACHE / f"confusable_cross_{db.name}.json"
    if path.exists():
        return json.load(open(path))
    from pipeline import schema_text
    schema, fks = schema_text(db)
    try:
        raw = _json(chat(CROSS_PROMPT.format(db=db.name, schema=schema, fks=fks), model=CROSS_MODEL, max_tokens=4000))
    except Exception as e:
        print(f"  cross groups for {db.name} failed: {type(e).__name__}", file=sys.stderr)
        raw = {}
    out = {"tables": [], "columns": []}
    tabs = set(db.tables)
    for g in raw.get("tables", []):
        ts = [str(t).lower() for t in g.get("tables", []) if str(t).lower() in tabs]
        if len(ts) >= 2:
            out["tables"].append({"tables": ts, "strength": float(g.get("strength", 0))})
    for g in raw.get("columns", []):
        cs = [str(c).lower() for c in g.get("columns", []) if str(c).lower() in db.columns]
        if len(cs) >= 2:
            out["columns"].append({"columns": cs, "strength": float(g.get("strength", 0))})
    json.dump(out, open(path, "w"), indent=1)
    return out


def column_strength(name: str, source: str = "both", min_n: int = 3) -> dict[tuple[str, str], float]:
    """(c1, c2) -> strength that a question on c1 could equally mean c2. Canonical column names."""
    db = load_database(name)
    cls = column_classes(db)
    out: dict[tuple[str, str], float] = {}
    if source in ("both", "catalogue"):
        n, N = collections.Counter(), collections.Counter()
        for c in annotate(name):
            own = canonical(c["atoms"], c["ops"], cls)
            for col in {a[-1] for a in own}:
                n[col] += 1
            pairs = set()
            for alt in c["alt"]:
                al = canonical(alt, c["ops"], cls)
                for a in own - al:
                    for b in al - own:
                        if a[0] == b[0] and a[-1] != b[-1]:
                            pairs.add((a[-1], b[-1]))
            for p in pairs:
                N[p] += 1
        for (a, b), k in N.items():
            if k >= min_n:
                out[(a, b)] = k / n[a]
    if source in ("schemax",):
        cg = cross_groups(db)
        groups = [g["columns"] and {"columns": g["columns"], "strength": g["strength"]} for g in cg["columns"]]
        for g in cg["tables"]:
            ts = g["tables"]
            names = [{c.name for c in db.columns.values() if c.table == t} for t in ts]
            for c in set.intersection(*names):
                groups.append({"columns": [f"{t}.{c}" for t in ts], "strength": g["strength"]})
        for g in groups:
            cols = [cls.get(c, c) for c in g["columns"]]
            for a in cols:
                for b in cols:
                    if a != b:
                        out[(a, b)] = max(out.get((a, b), 0.0), g["strength"])
    if source in ("both", "schema", "schemax"):
        for g in schema_groups(db):
            cols = [cls.get(c, c) for c in g["columns"]]
            for a in cols:
                for b in cols:
                    if a != b:
                        out[(a, b)] = max(out.get((a, b), 0.0), g["strength"])
    return out


def atom_alternatives(name: str, atoms: list[tuple], source: str = "both", floor: float = 0.1) -> np.ndarray:
    """W[a, b]: strength that atom b is an alternative reading of atom a (same role, other column)."""
    cs = column_strength(name, source)
    pos = {a: i for i, a in enumerate(atoms)}
    W = np.zeros((len(atoms), len(atoms)), dtype=np.float32)
    for a, i in pos.items():
        for (c1, c2), s in cs.items():
            if a[-1] == c1 and s >= floor:
                b = a[:-1] + (c2,)
                if b in pos:
                    W[i, pos[b]] = s
    if source == "schemax":                       # whole-table alternatives: "rows of t1" vs "rows of t2"
        for g in cross_groups(load_database(name))["tables"]:
            if g["strength"] < floor:
                continue
            for t1 in g["tables"]:
                for t2 in g["tables"]:
                    if t1 == t2:
                        continue
                    for a, b in ((("table", t1), ("table", t2)), (("group", t1 + ".*"), ("group", t2 + ".*"))):
                        if a in pos and b in pos:
                            W[pos[a], pos[b]] = max(W[pos[a], pos[b]], g["strength"])
    return W


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        d = load_database(nm)
        for g in schema_groups(d):
            print(nm, g["columns"], g["strength"], "|", g["why"][:90])
