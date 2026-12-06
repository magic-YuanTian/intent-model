"""Canonical intent space: remove distinctions that are artefacts of SQL, not of user intent.

Found by error analysis of the first probe (hybrid.py): most "errors" were pairs of atoms that
no user could tell apart.

  1. join atoms are dropped: the join path follows from the columns that are used.
  2. columns linked by a declared foreign key are one column (concert.stadium_id == stadium.stadium_id).
  3. COUNT(*) is ("count", "*"); a bare count of one table adds ("table", t), because what is
     counted is otherwise told by the other atoms.
  4. MIN/MAX of a column and ORDER BY that column with LIMIT are the same request for an
     extreme value: ("extreme", column).
  5. grouping by any column that is unique in table T (or a foreign key to it) is grouping by
     the rows of T: ("group", "T.*").
"""
from __future__ import annotations

import json

from base_intents import Database, find_meta


def column_classes(db: Database) -> dict[str, str]:
    """Map every column to its canonical column, using DECLARED foreign keys only (data-inferred
    joins may be coincidental). A foreign key is merged with the key it points to unless its table
    has several foreign keys to that same key (flights.source_airport and flights.dest_airport
    both point to airports.code but mean different things)."""
    meta = find_meta(db.name)[0]
    tabs = [t.lower() for t in meta["table_names_original"]]
    key = [None if ti < 0 else f"{tabs[ti]}.{c.lower()}" for ti, c in meta["column_names_original"]]
    fks = [(key[a], key[b]) for a, b in meta["foreign_keys"] if key[a] in db.columns and key[b] in db.columns]
    fan = {}
    for a, b in fks:
        fan.setdefault((a.split(".")[0], b), set()).add(a)
    parent = {k: k for k in db.columns}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in fks:
        if len(fan[(a.split(".")[0], b)]) == 1:
            ra, rb = sorted((find(a), find(b)))
            parent[rb] = ra
    cls = {k: find(k) for k in db.columns}
    # A class "identifies rows of table T" if one of its members is unique in T: grouping by any
    # such column gives the same groups, so they share one group atom.
    members = {}
    for k, r in cls.items():
        members.setdefault(r, []).append(k)
    ident = {}
    for r, ms in members.items():
        uniq = sorted(db.columns[m].table for m in ms
                      if db.columns[m].n_rows > 1 and db.columns[m].n_distinct == db.columns[m].n_rows)
        if uniq:
            for m in ms:
                ident[m] = uniq[0]
    cls["__rows__"] = ident                    # column -> table whose rows it identifies
    return cls


def canonical(atoms, ops, cls: dict) -> frozenset:
    atoms = {tuple(a) for a in atoms}
    ident = cls.get("__rows__", {})
    counts = {a for a in atoms if a[0] == "count"}
    out = set()
    if counts:
        out.add(("count", "*"))
        if len(counts) == 1 and all(a[0] in ("count", "join") for a in atoms):
            out.add(("table", next(iter(counts))[1]))        # bare "how many <rows of this table>"
    limit = "limit" in ops
    for a in atoms:
        kind = a[0]
        if kind in ("join", "count", "value"):
            continue
        col = cls.get(a[-1], a[-1])
        if kind == "agg":
            out.add(("extreme", col) if a[1] in ("min", "max") else ("agg", a[1], col))
        elif kind == "order" and limit:
            out.add(("extreme", col))
        elif kind == "group" and a[-1] in ident:
            out.add(("group", ident[a[-1]] + ".*"))
        else:
            out.add((kind, col))
    return frozenset(out)


def canonical_space(base_atoms, cls) -> list[tuple]:
    """All canonical atoms of a database, from its raw base intents."""
    out = {("count", "*")}
    for a in base_atoms:
        if a[0] == "count":
            out.add(("table", a[1]))
            continue
        out |= canonical([a], (), cls)
        if a[0] == "order":
            out |= canonical([a], ("limit",), cls)
    return sorted(out)
