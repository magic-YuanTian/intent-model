"""AmbiQT table-synonym and table-split categories as real databases.

  tbl-synonyms : table T is replaced by two tables with synonymous names and the same rows.
                 A question is ambiguous if its gold SQL uses T at all.
  tbl-split    : column T.c is also stored in a new table T_c(pk, c) joined on T's key.
                 A question is ambiguous if its gold SQL uses T.c (not only as a join key).

For each of the 20 Spider dev databases, the variant that AmbiQT uses most often is built.
The synonym names and split columns come from AmbiQT's released files.

    python ambiqt2.py make
    python ambiqt2.py build <shard> <n_shards>
"""
from __future__ import annotations

import collections
import copy
import json
import shutil
import sqlite3
import sys

from ambiqt import ROOT
from base_intents import SPIDER

BENCH = ROOT.parent / "AmbiQT" / "benchmark"
OUT = "modifications_tables.json"


def choose() -> list[dict]:
    out = []
    syn = collections.Counter()
    for x in json.load(open(BENCH / "tbl-synonyms" / "validation.json")):
        (t, s), = x["extra_table_map"].items()
        syn[(x["db_id"], t.lower(), tuple(v.lower() for v in s))] += 1
    seen = set()
    for (db, t, s), n in syn.most_common():
        if db not in seen:
            seen.add(db)
            out.append(dict(kind="tbl-synonyms", db=db, table=t, synonyms=list(s), n=n, name=f"{db}__T__{t}"))
    split = collections.Counter()
    pkeys = {}
    for x in json.load(open(BENCH / "tbl-split" / "validation.json")):
        (t, c), = x["split_map"].items()
        split[(x["db_id"], t.lower(), c.lower())] += 1
        pkeys[(x["db_id"], t.lower())] = {k.lower(): v.lower() for k, v in x["primary_key"].items()}[t.lower()]
    seen = set()
    for (db, t, c), n in split.most_common():
        if db not in seen:
            seen.add(db)
            out.append(dict(kind="tbl-split", db=db, table=t, column=c, pk=pkeys[(db, t)], n=n,
                            name=f"{db}__S__{t}__{c}"))
    return out


def _orig(meta, table):
    return next(o for o in meta["table_names_original"] if o.lower() == table)


def make_synonyms(m: dict, meta: dict) -> dict:
    meta = copy.deepcopy(meta)
    meta["db_id"] = m["name"]
    tnames = [t.lower() for t in meta["table_names_original"]]
    ti = tnames.index(m["table"])
    s1, s2 = m["synonyms"]
    orig = meta["table_names_original"][ti]
    meta["table_names_original"][ti] = s1
    meta["table_names"][ti] = s1.replace("_", " ")
    new_t = len(meta["table_names_original"])
    meta["table_names_original"].append(s2)
    meta["table_names"].append(s2.replace("_", " "))
    old_cols = [i for i, (t, _) in enumerate(meta["column_names_original"]) if t == ti]
    copy_of = {}
    for i in old_cols:
        copy_of[i] = len(meta["column_names_original"])
        meta["column_names_original"].append([new_t, meta["column_names_original"][i][1]])
        meta["column_names"].append([new_t, meta["column_names"][i][1]])
        meta["column_types"].append(meta["column_types"][i])
    fks = []
    for a, b in meta["foreign_keys"]:
        fks.append([a, b])
        if a in copy_of or b in copy_of:
            fks.append([copy_of.get(a, a), copy_of.get(b, b)])
    meta["foreign_keys"] = fks
    pks = []
    for p in meta["primary_keys"]:
        pks.append(p)
        if isinstance(p, int) and p in copy_of:
            pks.append(copy_of[p])
    meta["primary_keys"] = pks
    return meta, [f'ALTER TABLE "{orig}" RENAME TO "{s1}"', f'CREATE TABLE "{s2}" AS SELECT * FROM "{s1}"']


def make_split(m: dict, meta: dict) -> dict:
    meta = copy.deepcopy(meta)
    meta["db_id"] = m["name"]
    tnames = [t.lower() for t in meta["table_names_original"]]
    ti = tnames.index(m["table"])
    orig = meta["table_names_original"][ti]
    cols = {c.lower(): (i, c) for i, (t, c) in enumerate(meta["column_names_original"]) if t == ti}
    (pi, pk), (ci, col) = cols[m["pk"]], cols[m["column"]]
    new = f"{orig}_{col}"
    new_t = len(meta["table_names_original"])
    meta["table_names_original"].append(new)
    meta["table_names"].append(new.replace("_", " ").lower())
    base = len(meta["column_names_original"])
    for i in (pi, ci):
        meta["column_names_original"].append([new_t, meta["column_names_original"][i][1]])
        meta["column_names"].append([new_t, meta["column_names"][i][1]])
        meta["column_types"].append(meta["column_types"][i])
    meta["foreign_keys"].append([base, pi])
    meta["primary_keys"].append(base)
    return meta, [f'CREATE TABLE "{new}" AS SELECT "{pk}", "{col}" FROM "{orig}"']


def make() -> None:
    (ROOT / "database").mkdir(parents=True, exist_ok=True)
    spider = {d["db_id"]: d for d in json.load(open(SPIDER / "tables.json"))}
    metas, done = [], []
    for m in choose():
        try:
            meta, stmts = (make_synonyms if m["kind"] == "tbl-synonyms" else make_split)(m, spider[m["db"]])
            d = ROOT / "database" / m["name"]
            d.mkdir(exist_ok=True)
            dst = d / f"{m['name']}.sqlite"
            shutil.copy(SPIDER / "database" / m["db"] / f"{m['db']}.sqlite", dst)
            con = sqlite3.connect(dst)
            con.execute("PRAGMA foreign_keys = OFF")
            con.execute("PRAGMA legacy_alter_table = ON")
            for st in stmts:
                con.execute(st)
            con.commit()
            con.close()
        except Exception as e:
            print("skipped", m["name"], type(e).__name__, e)
            continue
        metas.append(meta)
        done.append(m)
        print("made", m["kind"], m["name"], f"({m['n']} AmbiQT examples)")
    old = json.load(open(ROOT / "tables.json"))
    names = {d["db_id"] for d in metas}
    json.dump([d for d in old if d["db_id"] not in names] + metas, open(ROOT / "tables.json", "w"), indent=1)
    json.dump(done, open(ROOT / OUT, "w"), indent=1)


def is_ambiguous(m: dict, atoms, joins_too: bool = True) -> bool:
    if m["kind"] == "tbl-synonyms":
        t = m["table"]
        return any((a[0] in ("count", "table") and a[1] == t) or
                   (a[0] == "join" and any(x.split(".")[0] == t for x in a[1:])) or
                   (a[0] not in ("count", "table", "join") and a[-1].split(".")[0] == t) for a in atoms)
    target = f"{m['table']}.{m['column']}"
    return any(a[0] != "join" and a[-1] == target for a in atoms)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make()
    else:
        import styled
        from base_intents import load_database
        from confusable import cross_groups, schema_groups
        for m in json.load(open(ROOT / OUT))[int(sys.argv[2])::int(sys.argv[3])]:
            try:
                styled.full(m["name"])
                db = load_database(m["name"])
                schema_groups(db)
                cross_groups(db)
                print("built", m["name"], flush=True)
            except Exception as e:
                print(m["name"], "FAILED", type(e).__name__, e, flush=True)
