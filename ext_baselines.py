"""External baselines on the test split the literature uses: the AMBROSIA re-split of IntentRL / AIR, 131 ambiguous and 309
clear questions on 85 databases (file from the benchmark authors' share, kept local in data/baselines_ext/resplit).

Every system gets the question exactly as in that file (attachment questions end with "Show them in one table.").
A system that returns SQL queries flags a question when at least two of them run and give different results (our protocol,
stated as such; no paper defines one).

    python ext_baselines.py ours            # GPU: features of our detector -> .cache/ext440_ours_<TAG>.pkl
    python ext_baselines.py report          # every system that has results
"""
import collections, csv, json, os, pickle, sqlite3, sys
import numpy as np
from vector_index import CACHE

SRC = "data/baselines_ext/resplit/resplit.bin"


def items(split="test"):
    """[{db, q, y, type, dump}] in file order."""
    import ambrosia as A
    csv.field_size_limit(10 ** 9)
    return [dict(db=A.db_name(r["db_file"]), q=r["question"], y=r["is_ambiguous"] == "True", type=r["ambig_type"], dump=r["db_dump_processed"], gold=r["gold_queries"])
            for r in csv.DictReader(open(SRC, encoding="utf8")) if r["split"] == split]


def results(db, sql, limit=2000):
    """Result of one query as a hashable multiset of rows, or None when it does not run."""
    from base_intents import load_database
    con = sqlite3.connect(f"file:{load_database(db).path}?mode=ro", uri=True)
    con.set_progress_handler(lambda: 1, 5_000_000)                       # stop runaway queries
    try:
        rows = con.execute(sql).fetchmany(limit)
        return tuple(sorted(collections.Counter(tuple(str(v) for v in r) for r in rows).items()))
    except Exception:
        return None
    finally:
        con.close()


def flag(db, sqls):
    """(flag, number of distinct results) for the SQL queries one system returned for one question."""
    res = {r for r in (results(db, s) for s in dict.fromkeys(x.strip() for x in sqls if x and x.strip())) if r is not None}
    return len(res) >= 2, len(res)


def ours():
    import detector as D, detector_eval as DE
    I = items(); by = collections.defaultdict(list)
    for x in I: by[x["db"]].append(x["q"])
    out = {}
    for k, (db, qs) in enumerate(by.items()):
        qs = list(dict.fromkeys(qs))
        for q, f in zip(qs, D.Detector(db).features(qs)):
            out[(db, q)] = f
        print(k, db, len(qs), flush=True)
    pickle.dump(out, open(CACHE / f"ext440_ours_{DE.TAG}{os.environ.get('GROUP_TAG', '')}.pkl", "wb"))


def prf(y, h):
    y, h = np.asarray(y, bool), np.asarray(h, bool); tp = (y & h).sum(); p = tp / max(h.sum(), 1); r = tp / max(y.sum(), 1)
    return f"F1 {200 * p * r / max(p + r, 1e-9):5.1f}  P {100 * p:5.1f}  R {100 * r:5.1f}  false alarms {100 * (h & ~y).sum() / max((~y).sum(), 1):5.1f}%"


def line(name, I, H):
    """H: {(db, q): bool}; questions without an answer are reported, not guessed."""
    J = [x for x in I if (x["db"], x["q"]) in H]; y = [x["y"] for x in J]; h = [H[(x["db"], x["q"])] for x in J]
    by = "  ".join(f"{t} {prf([a for a, x in zip(y, J) if x['type'] == t], [b for b, x in zip(h, J) if x['type'] == t])[:8]}" for t in ("scope", "attachment", "vague"))
    print(f"{name:44s} n {len(J):3d}  {prf(y, h)}  | {by}")


def report():
    import glob, detector as D
    I = items()
    for p in sorted(glob.glob(str(CACHE / "ext440_ours_*.pkl"))):
        F = pickle.load(open(p, "rb"))
        line("ours " + p.split("_")[-1][:-4], I, {k: D.score(f) >= .5 for k, f in F.items()})
    for p in sorted(glob.glob(str(CACHE / "ext440_flags_*.json"))):
        H = {(d, q): bool(v) for d, q, v in json.load(open(p))}
        line(p.split("flags_")[-1][:-5], I, H)


if __name__ == "__main__":
    {"ours": ours, "report": report}[sys.argv[1]](*sys.argv[2:])
