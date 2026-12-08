"""Are the readings of an exclusive group different on SOME database, or only on the current data?  (no LLM, no GPU)

group_probes.py runs the probe queries of a group on the current data.  Here every pair of probes also goes to a bounded
equivalence checker (VeriEQL as shipped with SpotIt+, schema with keys only): it searches for a database with at most
BOUND rows per table on which the two queries return different results.
    structure   "different"   a database separating the two readings exists (the checker shows it)
                "same"        none exists up to the bound: the readings are the same query
                "unknown"     the checker cannot parse or encode the pair, or runs out of time
Together with the outcome on the current data this gives the two layers of the definition:
    different by structure, different on the data    ambiguous now
    different by structure, same on the data         ambiguous by structure, not visible in the current data
    same by structure                                not a decision: drop the group

    python group_equiv.py run [gaps]     # BIRD -> .cache/group_equiv_bird[_gaps].json  (EQ_BOUND rows per table, default 3)
    python group_equiv.py report [gaps]
Setup of the checker (downloaded code, own directory, own environment): see RECIPE.md.
"""
import collections, functools, itertools, json, os, re, sqlite3, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from vector_index import CACHE

DL = os.environ.get("SPOTIT_DIR", "/home/yuan/research/intent/data/spotit_dl")
BOUND, LIMIT, JOBS = int(os.environ.get("EQ_BOUND", "3")), int(os.environ.get("EQ_LIMIT", "60")), 8
src = lambda gaps: CACHE / f"group_probes_bird{'_gaps' if gaps else ''}.json"
out = lambda gaps: CACHE / f"group_equiv_bird{'_gaps' if gaps else ''}.json"


def ident(s):
    """Identifier as the checker wants it (same rule as equiv_worker.clean)."""
    c = s.upper().replace(" ", "_"); c = re.sub(r"(\d+)-(\d+)", r"\1_\2", c); c = re.sub(r"([A-Z]+)-(\d+)", r"\1\2", c).replace("-", "_")
    return re.sub(r"_+", "_", re.sub(r"[^A-Z0-9_]", "", c)).strip("_")


@functools.lru_cache(None)
def schema(name):
    """({TABLE: {COLUMN: type}}, [primary and foreign keys]) of one database, read from its SQLite file."""
    from base_intents import load_database
    con = sqlite3.connect(f"file:{load_database(name).path}?mode=ro", uri=True); S, C = {}, []
    typ = lambda t: "INTEGER" if "INT" in t else "REAL" if any(k in t for k in ("REAL", "FLOA", "DOUB", "NUM", "DEC")) else "DATE" if "DATE" in t or "TIME" in t else "VARCHAR"
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
        cols = con.execute(f'PRAGMA table_info("{t}")').fetchall(); S[ident(t)] = {ident(c[1]): typ((c[2] or "").upper()) for c in cols}
        pk = [c[1] for c in sorted(cols, key=lambda c: c[5]) if c[5]]
        if pk:
            C.append({"primary": [{"value": f"{ident(t)}__{ident(c)}"} for c in pk]})
        for fk in con.execute(f'PRAGMA foreign_key_list("{t}")').fetchall():
            C.append({"foreign": [{"value": f"{ident(t)}__{ident(fk[3])}"}, {"value": f"{ident(fk[2])}__{ident(fk[4] or '')}"}]})
    one = {c["primary"][0]["value"].split("__")[0]: c["primary"][0]["value"] for c in C if "primary" in c and len(c["primary"]) == 1}
    for c in C:                                                      # a foreign key that names no column points to the primary key
        if "foreign" in c and c["foreign"][1]["value"].endswith("__"):
            c["foreign"][1]["value"] = one.get(c["foreign"][1]["value"][:-2], "")
    con.close(); ok = {f"{t}__{c}" for t in S for c in S[t]}
    return S, [c for c in C if all(v["value"] in ok for vs in c.values() for v in vs)]


def check(db, a, b):
    S, C = schema(db)
    env = dict(os.environ, VERIEQL_ROOT=f"{DL}/repo/verieql", PYTHONUTF8="1")
    try:
        p = subprocess.run([f"{DL}/venv/bin/python", "-I", "-c", "import sys,runpy; sys.argv=['w']; runpy.run_path(%r, run_name='__main__')" % os.path.abspath("equiv_worker.py")],
                           input=json.dumps(dict(a=a, b=b, schema=S, constraints=C, bound=BOUND)), capture_output=True, text=True, timeout=LIMIT, env=env, cwd=f"{DL}/work")
        return json.loads(p.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return dict(error="timeout")
    except Exception as e:
        return dict(error=f"worker: {type(e).__name__} {str(e)[:200]}")


def run(gaps=""):
    P = json.load(open(src(gaps))); R = json.load(open(out(gaps))) if out(gaps).exists() else {}
    todo = [(db, gi, i, j) for db, gs in P.items() for gi, g in enumerate(gs) for i, j in itertools.combinations(range(len(g.get("probes") or [])), 2)
            if f"{db}|{gi}|{i}|{j}" not in R]
    print(len(todo), "pairs to check, bound", BOUND, flush=True)
    f = lambda t: (t, check(t[0], P[t[0]][t[1]]["probes"][t[2]], P[t[0]][t[1]]["probes"][t[3]]))
    with ThreadPoolExecutor(JOBS) as ex:
        for n, (t, r) in enumerate(ex.map(f, todo)):
            R["|".join(map(str, t))] = r
            if n % 100 == 99:
                json.dump(R, open(out(gaps), "w")); print(n + 1, flush=True)
    json.dump(R, open(out(gaps), "w"))


def structure(R, db, gi, n):
    """One label per group from its pairs: different if every pair is separated, same if none, else mixed / unknown."""
    rs = [R.get(f"{db}|{gi}|{i}|{j}", dict(error="missing")) for i, j in itertools.combinations(range(n), 2)]
    if not rs or any("error" in r for r in rs):
        return "unknown"
    k = sum(not r["equivalent"] for r in rs)
    return "different" if k == len(rs) else "same" if k == 0 else "partly same"


def report(gaps=""):
    P = json.load(open(src(gaps))); R = json.load(open(out(gaps)))
    T = collections.Counter(); E = collections.Counter(); ex = collections.defaultdict(list)
    for db, gs in P.items():
        for gi, g in enumerate(gs):
            s = structure(R, db, gi, len(g.get("probes") or [])); T[g["source"], s, g["outcome"]] += 1
            if len(ex[s, g["outcome"]]) < 3:
                ex[s, g["outcome"]].append((db, g["name"], g["probes"][:2] if g.get("probes") else None))
    for r in R.values():
        E[(r.get("error") or "ok").split(":")[0][:40]] += 1
    print(f"pairs {len(R)}: " + ", ".join(f"{k} {v}" for k, v in E.most_common()))
    print(f"\n{'source':16s} {'by structure':14s} {'on the current data':22s} groups")
    for k, v in sorted(T.items()):
        print(f"{k[0]:16s} {k[1]:14s} {k[2]:22s} {v}")
    for k in (("same", "different"), ("different", "same"), ("same", "same")):
        print(f"\n== by structure {k[0]}, on the data {k[1]}")
        for db, n, p in ex[k]:
            print("  ", db, "|", n, "\n      " + "\n      ".join(x[:230] for x in p or []))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
