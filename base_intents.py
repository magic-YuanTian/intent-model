"""Build the base-intent space of a database.

A base intent is one atomic thing a question can ask of the database. It is grounded in the
schema and the stored data, not in SQL syntax:

    select   a column to show                      ("select", "orders.amount")
    filter   a column that is constrained          ("filter", "orders.order_date")
    value    a stored categorical value            ("value",  "orders.status", "shipped")
    agg      an aggregate of a column              ("agg", "sum", "orders.amount")
    count    counting rows of a table              ("count", "orders")
    group    a column to group by                  ("group",  "orders.customer_id")
    order    a column to sort by                   ("order",  "orders.amount")
    join     a relationship between two tables     ("join", "orders.customer_id", "customers.id")

Any query, including multi-condition and nested ones, is a combination of these atoms plus a
small closed set of operators (see coverage.py).
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import os
SPIDER = Path(os.environ.get("INTENT_SPIDER", "/home/yuan/research/SPA/dataset/spider"))   # only needed for the Spider databases
EXTRA_ROOTS = [Path(__file__).parent / "data" / "ambiqt_dbs",     # derived databases (see ambiqt.py)
               Path(__file__).parent / "data" / "ambrosia_dbs",  # AMBROSIA (see ambrosia.py)
               Path(__file__).parent / "data" / "bird_dbs",      # BIRD dev, 11 databases, links named bird__<db> (third source, clean test)
               Path(__file__).parent / "data" / "user_dbs"]      # any SQLite file added with `python cli.py add`
_META: dict = {}


def find_meta(name: str) -> tuple[dict, Path]:
    """tables.json entry of a database and the root directory it lives in."""
    if name not in _META:
        for root in [SPIDER] + EXTRA_ROOTS:
            if (root / "tables.json").exists():
                for d in json.load(open(root / "tables.json")):
                    _META.setdefault(d["db_id"], (d, root))
    return _META[name]
MAX_ENUM_VALUES = 50          # text columns with at most this many distinct values are enumerated
NUMERIC = ("int", "real", "num", "float", "double", "dec", "bool")


@dataclass
class Column:
    table: str
    name: str
    type: str
    n_distinct: int = 0
    values: list[str] = field(default_factory=list)   # all distinct values, lower-cased, text only
    samples: list = field(default_factory=list)
    raw: set = field(default_factory=set)             # all distinct stored values
    n_rows: int = 0
    data_numeric: bool = False                        # every stored value parses as a number
    samples_all: list = field(default_factory=list)   # distinct stored values, original case

    @property
    def key(self) -> str:
        return f"{self.table}.{self.name}"

    @property
    def numeric(self) -> bool:
        return self.data_numeric or any(t in self.type.lower() for t in NUMERIC)


@dataclass
class Database:
    name: str
    path: Path
    columns: dict[str, Column]                 # "table.col" -> Column, all lower-cased
    foreign_keys: set[frozenset[str]]          # {frozenset({"t1.c1", "t2.c2"}), ...}

    @property
    def tables(self) -> list[str]:
        return sorted({c.table for c in self.columns.values()})

    def schema(self) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for c in self.columns.values():
            out.setdefault(c.table, {})[c.name] = c.type or "text"
        return out


def load_database(name: str) -> Database:
    """Profile one Spider database: schema from tables.json, statistics from the stored data."""
    meta, root = find_meta(name)
    path = root / "database" / name / f"{name}.sqlite"
    con = sqlite3.connect(path)
    con.text_factory = lambda b: b.decode("utf-8", "ignore")
    tables = [t.lower() for t in meta["table_names_original"]]
    cols: dict[str, Column] = {}
    index: list[str | None] = []
    for (ti, cname), ctype in zip(meta["column_names_original"], meta["column_types"]):
        if ti < 0:
            index.append(None)
            continue
        col = Column(tables[ti], cname.lower(), ctype)
        try:
            rows = con.execute(
                f'SELECT DISTINCT "{cname}" FROM "{meta["table_names_original"][ti]}" '
                f'WHERE "{cname}" IS NOT NULL LIMIT 5000').fetchall()
        except sqlite3.Error:
            rows = []
        vals = [r[0] for r in rows]
        col.n_distinct = len(vals)
        col.samples = vals[:5]
        col.samples_all = vals[:500]
        col.raw = {str(v).strip().lower() for v in vals}
        col.data_numeric = bool(vals) and all(_is_number(v) for v in vals)
        try:
            col.n_rows = con.execute(
                f'SELECT COUNT(*) FROM "{meta["table_names_original"][ti]}"').fetchone()[0]
        except sqlite3.Error:
            col.n_rows = 0
        if not col.numeric:
            col.values = sorted({str(v).strip().lower() for v in vals})
        cols[col.key] = col
        index.append(col.key)
    fks = {frozenset({index[a], index[b]}) for a, b in meta["foreign_keys"] if index[a] and index[b]}
    # Joins inferred from the data are unreliable on toy databases (ids 1..5 everywhere), so
    # AMBROSIA databases use their declared foreign keys only.
    inferred = set() if root == EXTRA_ROOTS[1] else infer_joins(cols)
    return Database(name, path, cols, fks | inferred)


def _is_number(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def infer_joins(cols: dict[str, Column]) -> set[frozenset[str]]:
    """Joins found in the data: a column whose values all appear in a unique column of another table."""
    out = set()
    keys = [c for c in cols.values() if c.n_rows > 1 and c.n_distinct == c.n_rows]
    for src in cols.values():
        if src.n_distinct < 2:
            continue
        for dst in keys:
            if dst.table != src.table and src.raw <= dst.raw and src.data_numeric == dst.data_numeric:
                out.add(frozenset({src.key, dst.key}))
    return out


def enumerate_base_intents(db: Database) -> list[tuple]:
    """Rule-based enumeration. Every table, column, enumerable value and foreign key yields atoms."""
    atoms: list[tuple] = []
    for t in db.tables:
        atoms.append(("count", t))
    for c in db.columns.values():
        atoms += [("select", c.key), ("filter", c.key), ("group", c.key), ("order", c.key)]
        atoms += [("agg", "count", c.key), ("agg", "min", c.key), ("agg", "max", c.key)]
        if c.numeric:
            atoms += [("agg", "sum", c.key), ("agg", "avg", c.key)]
        elif 0 < c.n_distinct <= MAX_ENUM_VALUES:
            atoms += [("value", c.key, v) for v in c.values]
    for fk in db.foreign_keys:
        atoms.append(("join", *sorted(fk)))
    return atoms


if __name__ == "__main__":
    import collections
    import sys
    d = load_database(sys.argv[1] if len(sys.argv) > 1 else "concert_singer")
    a = enumerate_base_intents(d)
    print(d.name, "tables", len(d.tables), "columns", len(d.columns), "fks", len(d.foreign_keys))
    print("base intents:", len(a), dict(collections.Counter(x[0] for x in a)))
