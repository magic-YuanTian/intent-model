"""Cross-table element groups (TAXONOMY.md, kind E, "the same kind of column in several tables").

Structural enumeration, no LLM: columns in different tables whose names are the same, or one name ends
with the other ("headquarters_city" / "city"), are rival referents of that word when the question does
not say which table it means.  Key columns are skipped (they are join plumbing, not something a user
names), and columns merged into one class by a foreign key count once.
"""
import re
from canon import column_classes

MAX_MEMBERS = 5
SKIP = {"id", "code", "key"}


def _head(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", col.lower()).strip("_")


def candidates(db) -> list[dict]:
    cls = column_classes(db)
    keys = {k for fk in db.foreign_keys for k in fk}
    cols = [k for k in db.columns if cls.get(k, k) == k and k not in keys and not k.startswith("sqlite_")]
    heads = {k: _head(k.split(".")[1]) for k in cols}
    cols = [k for k in cols if heads[k] not in SKIP and not heads[k].endswith("_id") and len(heads[k]) >= 3]
    groups = {}
    for h in sorted({heads[k] for k in cols}, key=len):
        ms = [k for k in cols if heads[k] == h or (len(h) >= 4 and heads[k].endswith("_" + h))]
        if len({k.split(".")[0] for k in ms}) < 2:
            continue
        best = {}                                           # one column per table: the closest name
        for k in sorted(ms, key=lambda k: len(heads[k])):
            best.setdefault(k.split(".")[0], k)
        ms = sorted(best.values())
        if 2 <= len(ms) <= MAX_MEMBERS:
            groups[tuple(ms)] = dict(kind="columns", members=ms, entity="", phrases=[h.replace("_", " ")], source="cross")
    return list(groups.values())
