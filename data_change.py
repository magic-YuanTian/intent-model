"""The two layers of an exclusive group.  Layer 1: the group and its probe queries, built once per database (schema rules and
offline LLM).  Layer 2: whether the group is ACTIVE, i.e. its probes return different results on the data as it is now.
Layer 2 is recomputed with no LLM whenever the data changes (group_probes.verify).

This script measures how much layer 2 moves with the data: every table of a database is cut to a random share of its rows
(the database "earlier"), the probes are rerun, and the outcome is compared with the full database ("later").

    python data_change.py run 0.5      # -> .cache/data_change_0.5.json
    python data_change.py report 0.5
"""
import collections, copy, json, shutil, sqlite3, sys, tempfile
from pathlib import Path
import group_probes as GP
from base_intents import load_database
from vector_index import CACHE


def shrink(src, dst, keep, seed=0):
    shutil.copy(src, dst)
    con = sqlite3.connect(dst); con.execute("PRAGMA foreign_keys=OFF"); con.text_factory = lambda b: b.decode("utf-8", "replace")
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
        n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        if n >= 4:                                                   # tiny tables stay whole
            con.execute(f'DELETE FROM "{t}" WHERE rowid IN (SELECT rowid FROM "{t}" ORDER BY (rowid * 2654435761 + {seed}) % 1000003 LIMIT {int(n * (1 - keep))})')
    con.commit(); con.close()


def run(keep):
    full = json.load(open(GP.OUT)); res = {}
    tmp = Path(tempfile.mkdtemp(prefix="data_change_"))
    for i, name in enumerate(n for n in full if GP._src(n) != "AmbiQT variant"):
        try:
            db = load_database(name); p = tmp / "x.sqlite"; shrink(db.path, p, float(keep))
            con = sqlite3.connect(f"file:{p}?mode=ro", uri=True); con.text_factory = lambda b: b.decode("utf-8", "replace")
            small = copy.copy(db); small.path = p
            res[name] = [GP.verify(con, small, {k: v for k, v in g.items() if k not in ("outcome", "probes")})[0] for g in full[name]]
            con.close()
        except Exception as e:
            print("skip", name, repr(e)[:100], flush=True)
        if i % 50 == 0:
            print(i, flush=True)
    shutil.rmtree(tmp); json.dump(res, open(CACHE / f"data_change_{keep}.json", "w"))


def report(keep):
    full = json.load(open(GP.OUT)); res = json.load(open(CACHE / f"data_change_{keep}.json"))
    act = lambda o: "active" if o in GP.PASS else "unchecked" if o == "unchecked" else "inactive"
    for S in ("Spider", "AMBROSIA"):
        c = collections.Counter(); t = collections.Counter()
        for d, os_ in res.items():
            if GP._src(d) == S:
                for g, o in zip(full[d], os_):
                    c[act(o), act(g["outcome"])] += 1
                    if act(o) != act(g["outcome"]):
                        t[GP.typ(g), act(o) + " -> " + act(g["outcome"])] += 1
        n = sum(c.values())
        print(f"\n{S}: {n} groups; rows = on {keep} of the data, columns = on all the data")
        for a in ("active", "inactive", "unchecked"):
            print(f"  {a:10s} " + " ".join(f"{b}: {c[a, b]:6d} ({100 * c[a, b] / n:4.1f}%)" for b in ("active", "inactive", "unchecked")))
        for k, v in t.most_common(8):
            print("    ", v, k)


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](sys.argv[2])
