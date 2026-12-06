"""Value-substitution augmentation of a catalogue, using the stored data only (no LLM).

If a catalogue question mentions a literal of its SQL ("singers from France", country = 'France'),
copies are made with other stored values of the same column ("singers from Japan"). The intent is
unchanged. This teaches the per-database probe that ANY stored value of a column signals a
condition on that column, not only the few sample values the LLM happened to use.
"""
from __future__ import annotations

import random
import re

import sqlglot
from sqlglot import exp

from base_intents import Database


def literals(sql: str) -> list[tuple[str, str]]:
    """(column name, string literal) for comparisons in the SQL."""
    out = []
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return out
    for node in tree.find_all(exp.EQ, exp.NEQ, exp.Like):
        l, r = node.this, node.expression
        if isinstance(l, exp.Column) and isinstance(r, exp.Literal) and r.is_string:
            out.append((l.name.lower(), r.this))
    return out


def augment(cat: list[dict], db: Database, k: int = 2, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    by_name: dict[str, list] = {}
    for c in db.columns.values():
        if not c.data_numeric:
            by_name.setdefault(c.name, []).append(c)
    out = []
    for item in cat:
        for col, lit in literals(item["sql"]):
            lit = lit.strip("%")
            if len(lit) < 2 or not re.search(re.escape(lit), item["question"], re.I):
                continue
            pool = [v for c in by_name.get(col, []) if lit.lower() in c.raw
                    for v in c.samples_all if str(v).lower() != lit.lower()]
            for v in rng.sample(pool, min(k, len(pool))):
                q = re.sub(re.escape(lit), lambda _: str(v), item["question"], flags=re.I)
                out.append(dict(item, question=q, source="value-swap"))
            break                                   # one literal per question is enough
    return out
