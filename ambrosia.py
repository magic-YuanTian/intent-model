"""AMBROSIA (Saparina & Lapata, NeurIPS 2024 D&B) as a second, natural ambiguity benchmark.

Each AMBROSIA test item is a question on a small SQLite database, labelled ambiguous or not
(unambiguous items are the human-written interpretations of the ambiguous ones). We register the
databases like Spider ones (a Spider-style tables.json generated from the SQLite files), run the
normal offline pipeline on each, and score the questions with thresholds chosen on AmbiQT dev.

    python ambrosia.py register            # databases + tables.json
    python ambrosia.py build <shard> <n>   # offline pipeline per database
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE / "data" / "ambrosia_dl" / "extracted"
ROOT = HERE / "data" / "ambrosia_dbs"
TYPES = ("vague",)


_NAMES: dict = {}


def db_name(db_file: str) -> str:
    """Unique name per database file. Different domains reuse the same file stem, so the first file
    of a stem (test split first) is "amb__<stem>" and later ones get the domain appended."""
    if not _NAMES:
        rows = list(csv.DictReader(open(SRC / "data" / "ambrosia.csv")))
        taken = set()
        for split in ("test", "few_shot_examples"):
            for r in rows:
                f = r["db_file"]
                if r["split"] != split or f in _NAMES:
                    continue
                name = "amb__" + re.sub(r"[^A-Za-z0-9_]", "_", Path(f).stem)
                if name in taken:
                    name += "__" + re.sub(r"[^A-Za-z0-9_]", "_", Path(f).parts[-3]).lower()
                taken.add(name)
                _NAMES[f] = name
    return _NAMES[db_file]


def test_rows(types=TYPES, split="test") -> list[dict]:
    """Rows of one split: "test", or "few_shot_examples" (disjoint databases; our dev set)."""
    rows = [r for r in csv.DictReader(open(SRC / "data" / "ambrosia.csv"))
            if r["split"] == split and r["ambig_type"] in types]
    for r in rows:
        r["db"] = db_name(r["db_file"])
        r["label"] = r["is_ambiguous"] == "True"
        r["gold_first"] = r["gold_queries"].split("\n\n")[0].strip()
    return rows


def tables_json(name: str, path: Path) -> dict:
    con = sqlite3.connect(path)
    tabs = [t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    cols, types, pks, fks = [[-1, "*"]], ["text"], [], []
    index = {}
    for ti, t in enumerate(tabs):
        for cid, cname, ctype, notnull, dflt, pk in con.execute(f'PRAGMA table_info("{t}")'):
            index[(t.lower(), cname.lower())] = len(cols)
            cols.append([ti, cname])
            ct = (ctype or "").lower()
            types.append("number" if any(k in ct for k in ("int", "real", "num", "float", "double", "dec")) else "text")
            if pk:
                pks.append(len(cols) - 1)
    for t in tabs:
        for row in con.execute(f'PRAGMA foreign_key_list("{t}")'):
            ref_t, frm, to = row[2], row[3], row[4]
            a = index.get((t.lower(), frm.lower()))
            if to is None:                       # reference to the primary key
                to = next((c for (tt, c), i in index.items() if tt == ref_t.lower() and i in pks), None)
            b = index.get((ref_t.lower(), (to or "").lower()))
            if a and b:
                fks.append([a, b])
    return {"db_id": name, "table_names_original": tabs, "table_names": [t.lower().replace("_", " ") for t in tabs],
            "column_names_original": cols, "column_names": [[t, c.lower().replace("_", " ")] for t, c in cols],
            "column_types": types, "primary_keys": pks, "foreign_keys": fks}


def register() -> None:
    (ROOT / "database").mkdir(parents=True, exist_ok=True)
    metas = {}
    for r in test_rows() + test_rows(split="few_shot_examples"):
        if r["db"] in metas:
            continue
        src = SRC / r["db_file"]
        d = ROOT / "database" / r["db"]
        d.mkdir(exist_ok=True)
        dst = d / f"{r['db']}.sqlite"
        shutil.copy(src, dst)
        metas[r["db"]] = tables_json(r["db"], dst)
    json.dump(list(metas.values()), open(ROOT / "tables.json", "w"), indent=1)
    print(f"registered {len(metas)} databases")


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register()
    else:
        import styled
        from base_intents import load_database
        from confusable import cross_groups, schema_groups
        split = sys.argv[4] if len(sys.argv) > 4 else "test"
        names = sorted({r["db"] for r in test_rows(split=split)})
        for nm in names[int(sys.argv[2])::int(sys.argv[3])]:
            try:
                styled.build(nm)
                db = load_database(nm)
                schema_groups(db)
                cross_groups(db)
                print("built", nm, flush=True)
            except Exception as e:
                print(nm, "FAILED", type(e).__name__, e, flush=True)
