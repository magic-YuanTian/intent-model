"""Per-member naming evidence for an exclusive group, grounded in the database (no LLM).

A question resolves a group when it points at one member. Three kinds of pointing:
  name   : it uses a word of the member's own name that no other member has; words are compared
           by a light stem, so "produced" / "production" match "producer"
  value  : it quotes a stored value that occurs in this member's column and in no other member's
  (the cross-encoder supplies the soft, paraphrase-level evidence separately)

Also: join_pair(db, members) flags groups that are only a column and the copy of it another table
uses to refer to it (their stored values coincide) - these are join columns, not alternatives.
"""
from __future__ import annotations

import re

import numpy as np

_WORD = re.compile(r"[a-z]+")
_SUFFIX = ("ations", "ation", "ions", "ion", "ings", "ing", "ers", "ors", "er", "or", "ies", "ed", "es", "s", "y", "e")


def stem(w: str) -> str:
    for suf in _SUFFIX:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def name_words(member: str) -> set[str]:
    c = member.split(".")[-1]
    c = re.sub(r"([a-z])([A-Z])", r"\1 \2", c).lower()
    return {stem(w) for w in _WORD.findall(c)}


def name_evidence(q: str, members: list[str]) -> np.ndarray:
    qw = {stem(w) for w in _WORD.findall(q.lower())}
    qraw = set(_WORD.findall(q.lower()))
    toks = [name_words(m) for m in members]
    raw = [re.sub(r"[^a-z]", "", m.split(".")[-1].lower()) for m in members]
    out = np.zeros(len(members))
    for i in range(len(members)):
        if len(toks[i]) == 1 and len(raw[i]) >= 10:            # glued CamelCase name: match by substring
            others = raw[:i] + raw[i + 1:]
            out[i] = float(any(len(w) >= 4 and w in raw[i] and not any(w in o for o in others) for w in qraw))
        else:
            d = toks[i] - set().union(*(toks[:i] + toks[i + 1:]))
            out[i] = len(d & qw) / len(d) if d else 0.0
    return out


def value_evidence(q: str, members: list[str], db) -> np.ndarray:
    """1 for a member whose column holds a value quoted in the question that no other member holds."""
    ql = " " + re.sub(r"[^a-z0-9]+", " ", q.lower()) + " "
    hits = []
    for m in members:
        col = db.columns.get(m)
        vals = set()
        if col is not None:
            for v in col.values:
                v2 = re.sub(r"[^a-z0-9]+", " ", str(v).lower()).strip()
                if len(v2) >= 3 and not v2.isdigit() and f" {v2} " in ql:
                    vals.add(v2)
        hits.append(vals)
    out = np.zeros(len(members))
    for i, h in enumerate(hits):
        others = set().union(*(hits[:i] + hits[i + 1:])) if len(hits) > 1 else set()
        out[i] = float(bool(h - others))
    return out


def join_pair(db, members: list[str]) -> bool:
    """Columns of different tables whose stored values coincide: a key and its reference."""
    cols = [db.columns.get(m) for m in members]
    if any(c is None for c in cols) or len({c.table for c in cols}) < 2:
        return False
    sets = [set(c.raw) for c in cols]
    if any(len(s) < 3 for s in sets):
        return False
    a = sets[0]
    return all(len(a & s) / min(len(a), len(s)) >= 0.8 for s in sets[1:])
