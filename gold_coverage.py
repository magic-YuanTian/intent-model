"""Coverage of the offline sites against benchmark gold, automatically (no LLM, no model).

AMBROSIA gives each ambiguous question several gold queries (one per reading).  For every ambiguous test question:
  results differ   the gold queries return different results on the database (the definition of ambiguity we use)
  covered          a site of the database accounts for the difference between the gold queries:
     vague        a site with column readings of which two gold queries use different ones
     scope        a site "every P or Q through T" whose three tables are all used by the gold queries
     attachment   a site "kinds of T by c" / 'condition on "w" over several tables' whose elements are used by the gold queries
  verified         ... and that site passes the execution check of site_verify.py (not same / empty)
    python gold_coverage.py
"""
import collections, csv, json, re, sqlite3
import sqlglot
from sqlglot import exp
import ambrosia as A, site_verify as SV
from base_intents import load_database
from vector_index import CACHE

OUT = CACHE / "gold_coverage.json"


def parts(sql):
    """(tables, columns) named in a query, lower case, unqualified."""
    try:
        t = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return None
    return ({x.name.lower() for x in t.find_all(exp.Table)}, {x.name.lower() for x in t.find_all(exp.Column)})


def run_sql(con, sql):
    try:
        return sorted(map(repr, con.execute(sql).fetchall()))
    except sqlite3.Error:
        return None


def covering(row, golds, sites):
    P = [parts(g) for g in golds]
    if any(p is None for p in P):
        return None
    tabs = set.union(*[p[0] for p in P]); cols = set.union(*[p[1] for p in P])
    typ = row["ambig_type"]
    out = []
    for s in sites:
        n, m = s["name"], [x.lower() for x in s["members"]]
        if typ == "vague":
            if not m or n == "join path" or s["source"] == "rule" and not n.startswith('"'):
                continue                                                  # element sites only: word groups and same-word sites
            used = [[x for x in m if ((x.split(".")[0] in p[0] and x.split(".")[1] in p[1]) if "." in x else x in p[0])] for p in P]
            if any(set(u) - set(v) and set(v) - set(u) for i, u in enumerate(used) for v in used[i + 1:]):   # two gold queries pick different members
                out.append(s)
        elif typ == "scope":
            if n.startswith("every ") and set(m) <= tabs:
                out.append(s)
        else:
            if (n.startswith("kinds of") and m[0].split(".")[0] in tabs and m[0].split(".")[1] in cols) or \
               (n.startswith("condition on") and sum(x.split(".")[0] in tabs for x in m) >= 2):
                out.append(s)
    return out


def main():
    rows = [r for r in csv.DictReader(open(A.SRC / "data" / "ambrosia.csv")) if r["split"] == "test" and r["is_ambiguous"] == "True"]
    res, cache = [], {}
    for r in rows:
        name = A.db_name(r["db_file"])
        golds = [g.strip() for g in r["gold_queries"].split("\n\n") if g.strip()]
        if name not in cache:
            try:
                db = load_database(name)
                con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True)
                con.text_factory = lambda b: b.decode("utf-8", "replace")
                ss = [dict(s, outcome=SV.check(con, db, s)[0]) for s in SV.sites(name, db)]
                cache[name] = (con, ss, (CACHE / f"groups_verify3_{name}.json").exists())
            except Exception as e:
                cache[name] = None
        if cache[name] is None:
            continue
        con, ss, built = cache[name]
        ex = [run_sql(con, g) for g in golds]
        differ = None if any(e is None for e in ex) else len({tuple(e) for e in ex}) > 1
        cov = covering(r, golds, ss)
        res.append(dict(db=name, q=r["question"], type=r["ambig_type"], n_gold=len(golds), differ=differ, built=built,
                        parsed=cov is not None, covered=bool(cov), verified=bool(cov) and any(s["outcome"] not in ("same", "empty") for s in cov),
                        sources=sorted({s["source"] for s in cov}) if cov else []))
    json.dump(res, open(OUT, "w"))
    print(len(rows), "ambiguous test questions,", len(res), "with a loadable database")
    report()


def report():
    res = json.load(open(OUT))
    for typ in ("vague", "scope", "attachment"):
        for lab, sel in (("all", lambda x: True), ("word groups built", lambda x: x["built"])):
            R = [x for x in res if x["type"] == typ and x["parsed"] and x["n_gold"] > 1 and sel(x)]
            if not R or (typ != "vague" and lab != "all"):
                continue
            d = [x for x in R if x["differ"]]
            f = lambda xs, k: f"{sum(bool(x[k]) for x in xs)}/{len(xs)} ({100 * sum(bool(x[k]) for x in xs) / max(len(xs), 1):.0f}%)"
            print(f"{typ:10s} {lab:18s} n {len(R):4d} | gold results differ {f(R, 'differ')} | covered {f(R, 'covered')} | covered and verified {f(R, 'verified')} | of those whose results differ: covered {f(d, 'covered')}, verified {f(d, 'verified')}")
            if typ == "vague":
                print("           covered by:", dict(collections.Counter("+".join(x["sources"]) for x in R if x["covered"])))


if __name__ == "__main__":
    import sys
    report() if sys.argv[1:] == ["report"] else main()
