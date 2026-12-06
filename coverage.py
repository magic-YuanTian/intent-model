"""Coverage check: can every gold SQL query of a database be expressed with its base intents?

Each gold query is parsed, its table aliases are resolved, and it is decomposed into the same
atoms that base_intents.enumerate_base_intents produces. Nested subqueries need no special
handling: their atoms are collected like any others and "subquery" is recorded as an operator.
"""
from __future__ import annotations

import collections
import json
import sys

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

from base_intents import SPIDER, Database, enumerate_base_intents, load_database

AGGS = {exp.Count: "count", exp.Sum: "sum", exp.Avg: "avg", exp.Min: "min", exp.Max: "max"}
# Closed operator vocabulary, independent of any database.
OPERATORS = {
    exp.Distinct: "distinct", exp.Limit: "limit", exp.Having: "having", exp.Union: "union",
    exp.Intersect: "intersect", exp.Except: "except", exp.Not: "not", exp.Like: "like",
    exp.Between: "between", exp.In: "in", exp.Or: "or", exp.And: "and",
    exp.Add: "arith", exp.Sub: "arith", exp.Mul: "arith", exp.Div: "arith",
    exp.EQ: "cmp", exp.NEQ: "cmp", exp.GT: "cmp", exp.GTE: "cmp", exp.LT: "cmp", exp.LTE: "cmp",
}


def _clause(col: exp.Column) -> tuple[str, str | None]:
    """Which clause a column sits in, and the aggregate wrapped around it, if any."""
    agg = None
    node = col
    while node.parent is not None:
        parent = node.parent
        if agg is None and type(parent) in AGGS:
            agg = AGGS[type(parent)]
        if isinstance(parent, exp.Join):
            return "join", agg
        if isinstance(parent, (exp.Where, exp.Having)):
            return "filter", agg
        if isinstance(parent, exp.Group):
            return "group", agg
        if isinstance(parent, exp.Order):
            return "order", agg
        if isinstance(parent, exp.Select):
            return "select", agg
        node = parent
    return "select", agg


def decompose(sql: str, db: Database) -> tuple[set[tuple], set[str], list[tuple[str, str]]]:
    """Return (atoms, operators, equality literals as (column key, value))."""
    tree = sqlglot.parse_one(sql, read="sqlite")
    tree = qualify(tree, schema=db.schema(), dialect="sqlite", quote_identifiers=False,
                   validate_qualify_columns=False, identify=False)
    ops = {name for cls, name in OPERATORS.items() if tree.find(cls)}
    # `x IN (SELECT y FROM ...)` links two tables exactly like a join: x and y are not asked for.
    for node in list(tree.find_all(exp.In)):
        sub = node.args.get("query")
        if sub is not None and isinstance(node.this, exp.Column):
            inner = sub.this if isinstance(sub, exp.Subquery) else sub
            if isinstance(inner, exp.Select):
                node.set("this", exp.null())
                inner.set("expressions", [exp.Literal.number(1)])
    atoms: set[tuple] = set()
    literals: list[tuple[str, str]] = []
    n_select = 0
    for scope in traverse_scope(tree):
        n_select += 1
        real = {alias: src.name.lower() for alias, src in scope.sources.items()
                if isinstance(src, exp.Table)}

        def key(c: exp.Column) -> str | None:
            t = real.get(c.table)
            k = f"{t}.{c.name.lower()}" if t else None
            return k if k in db.columns else None

        for c in scope.columns:
            k = key(c)
            if k is None:
                continue      # output of a derived table, or a double-quoted string literal
            clause, agg = _clause(c)
            if clause == "join":
                continue
            if agg:
                atoms.add(("agg", agg, k))
            if clause in ("filter", "group", "order") and not (agg and clause != "filter"):
                atoms.add((clause, k))
            elif clause == "select" and not agg:
                atoms.add(("select", k))
        for star in scope.expression.find_all(exp.Count):
            if isinstance(star.this, exp.Star):
                atoms.update(("count", t) for t in real.values())
        for join in scope.expression.args.get("joins") or []:
            for eq in join.find_all(exp.EQ):
                l, r = eq.this, eq.expression
                if isinstance(l, exp.Column) and isinstance(r, exp.Column) and key(l) and key(r):
                    atoms.add(("join", *sorted((key(l), key(r)))))
        for eq in scope.expression.find_all(exp.EQ):
            l, r = eq.this, eq.expression
            if isinstance(l, exp.Column) and key(l):
                if isinstance(r, exp.Literal) and r.is_string:
                    literals.append((key(l), r.this.strip().lower()))
                elif isinstance(r, exp.Column) and not r.table and not key(r):
                    literals.append((key(l), r.name.strip().lower()))   # "double-quoted" string
    if n_select > 1:
        ops.add("subquery")
    return atoms, ops, literals


def check_database(name: str, queries: list[str]) -> dict:
    db = load_database(name)
    base = set(enumerate_base_intents(db))
    out = {"db": name, "n_base": len(base), "kinds": collections.Counter(a[0] for a in base),
           "n_queries": 0, "covered": 0, "failed": 0, "missing": collections.Counter(),
           "missing_examples": {}, "ops": collections.Counter(), "nested": 0, "nested_covered": 0,
           "lit_total": 0, "lit_in_data": 0, "lit_enumerated": 0,
           "tables": len(db.tables), "columns": len(db.columns), "fks": len(db.foreign_keys)}
    # Data coverage: is every table, column and foreign key reachable from some base intent?
    touched = {a[1] for a in base if a[0] in ("select", "filter")}
    out["cols_touched"] = len(touched & set(db.columns))
    out["tables_touched"] = len({a[1] for a in base if a[0] == "count"} & set(db.tables))
    for sql in queries:
        try:
            atoms, ops, lits = decompose(sql, db)
        except Exception:
            out["failed"] += 1
            continue
        out["n_queries"] += 1
        out["ops"].update(ops)
        miss = atoms - base
        nested = "subquery" in ops or bool(ops & {"union", "intersect", "except"})
        out["nested"] += nested
        if not miss:
            out["covered"] += 1
            out["nested_covered"] += nested
        for m in miss:
            kind = m[0] if m[0] != "agg" else f"agg:{m[1]}"
            out["missing"][kind] += 1
            out["missing_examples"].setdefault(kind, (m, sql))
        for k, v in lits:
            out["lit_total"] += 1
            col = db.columns[k]
            if v in col.values:
                out["lit_in_data"] += 1
                out["lit_enumerated"] += ("value", k, v) in base
    return out


def main(split: str = "dev.json") -> None:
    by_db: dict[str, list[str]] = collections.defaultdict(list)
    for r in json.load(open(SPIDER / split)):
        by_db[r["db_id"]].append(r["query"])
    tot = collections.Counter()
    missing, ops, examples = collections.Counter(), collections.Counter(), {}
    print(f"{'database':28s} {'base':>5s} {'queries':>7s} {'covered':>8s}")
    for name, queries in sorted(by_db.items()):
        r = check_database(name, queries)
        print(f"{name:28s} {r['n_base']:5d} {r['n_queries']:7d} {r['covered'] / max(r['n_queries'], 1):8.1%}")
        for k in ("n_queries", "covered", "failed", "nested", "nested_covered", "lit_total",
                  "lit_in_data", "lit_enumerated", "n_base", "tables", "columns", "fks",
                  "cols_touched", "tables_touched"):
            tot[k] += r[k]
        missing.update(r["missing"])
        ops.update(r["ops"])
        for k, v in r["missing_examples"].items():
            examples.setdefault(k, v)
    n = tot["n_queries"]
    print(f"\ndatabases: {len(by_db)}   base intents: {tot['n_base']}   unparsed queries: {tot['failed']}")
    print(f"data coverage: tables {tot['tables_touched']}/{tot['tables']}, "
          f"columns {tot['cols_touched']}/{tot['columns']}, foreign keys {tot['fks']}")
    print(f"query coverage: {tot['covered']}/{n} = {tot['covered'] / n:.1%}")
    print(f"  nested or set-op queries: {tot['nested_covered']}/{tot['nested']} = "
          f"{tot['nested_covered'] / max(tot['nested'], 1):.1%}")
    print(f"string literals in equality conditions: {tot['lit_total']}; "
          f"found in the stored data {tot['lit_in_data'] / max(tot['lit_total'], 1):.1%}; "
          f"enumerated as value atoms {tot['lit_enumerated'] / max(tot['lit_total'], 1):.1%}")
    print("missing atoms by kind:", dict(missing.most_common()))
    for k, (atom, sql) in examples.items():
        print(f"  e.g. {k}: {atom}\n       {sql}")
    print("operators used:", dict(ops.most_common()))


if __name__ == "__main__":
    main(*sys.argv[1:])
