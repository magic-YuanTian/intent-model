"""Independent proposer of ambiguity sites: an LLM that never sees our sites lists the sites of a database directly.
Used for (1) the baseline "ask an LLM for the sites" and (2) a per-database coverage estimate from the overlap of two
independent lists (capture-recapture).
    python site_propose.py export <tag> <run>      # jobs for the pilot databases (task site_propose_<tag>_r<run>)
    python site_propose.py score <tag>             # coverage against AMBROSIA gold, execution check, overlap, estimates
"""
import collections, csv, json, random, sqlite3, sys
import ambrosia as A, gold_coverage as G, offline_llm as OL, site_verify as SV
from base_intents import load_database
from vector_index import CACHE

PROMPT = """You are preparing a text-to-SQL system for one database. Users ask in plain English and never see the schema.

List the AMBIGUITY SITES of this database: the places where a natural question can be read in two or more ways that
give DIFFERENT results on this database. Be complete: list every site you can find, not only the obvious ones.

Use exactly these site types:
- "element":     a word or phrase that could mean different columns or tables.
                 "items": the competing columns as "table.column" (or table names when whole tables compete).
- "scope":       two kinds of things linked many-to-many, so that "the Q every P has" can mean each P with its own Q,
                 or only the Q common to all P.  "items": [table of P, table of Q, linking table].
- "attachment":  "A and B that <condition>": the condition can apply to B only or to both.
                 "items": the column whose values name the kinds A and B ("table.column"), or the two tables of A and B.
- "other":       any other site (counting rows or distinct things, a stored total or a computed one, and / or,
                 a vague cut-off, ...).  "items": the columns or tables involved.

Database: {db}
{schema}

Answer with JSON only:
{{"sites": [{{"type": "element|scope|attachment|other", "cue": "the wording that triggers it", "items": ["..."], "readings": ["...", "..."]}}]}}
Use the exact table and column names of the schema in "items"."""


PROMPT2 = """You are preparing a text-to-SQL system for one database. Users ask in plain English and never see the schema.

List the AMBIGUITY SITES of this database: the places where a natural question can be read in two or more ways that
give DIFFERENT results on this database. Be complete: go through every table and every pair of related tables, and
list every site you can find, not only the obvious ones.

Use exactly these site types:
- "element":     a word or phrase that could mean different columns or tables (also columns of different tables with
                 different names, and two tables that hold the same kind of thing).
                 "items": the competing columns as "table.column" (or table names when whole tables compete).
- "scope":       two kinds of things linked many-to-many, so that "the Q every P has" can mean each P with its own Q,
                 or only the Q common to all P.  "items": [table of P, table of Q, linking table].
- "attachment":  "A and B that <condition>": the condition can apply to B only or to both.
                 "items": the column whose values name the kinds A and B ("table.column"), or the two tables of A and B.
- "count":       "how many / average ..." over a one-to-many link: over the rows, or over the distinct things.
                 "items": [table whose rows are counted, table of the distinct things].
- "cutoff":      a vague word ("recent", "large", "popular", "top") needs a cut-off the question does not give.
                 "items": the one column it cuts ("table.column"), or [child table, parent table] when it cuts the
                 number of child rows per parent.
- "either_both": "the X with A and B": one X that has both values, or the X with either value.
                 "items": the table whose rows carry the values.
- "stored":      a stored total or summary next to the detail rows it could be computed from.
                 "items": [the stored column, the table of the detail rows].
- "other":       any site that fits none of the types above.  "items": the columns or tables involved.

Database: {db}
{schema}

Answer with JSON only:
{{"sites": [{{"type": "...", "cue": "the wording that triggers it", "items": ["..."], "readings": ["...", "..."]}}]}}
Use the exact table and column names of the schema in "items"."""


def pilot_dbs(n=4, seed=0):
    sp = json.load(open("ambrosia_split.json"))
    R = [x for x in json.load(open(G.OUT)) if x["parsed"] and x["n_gold"] > 1 and x["differ"]]
    rng, out = random.Random(seed), []
    for typ in ("vague", "scope", "attachment"):
        dbs = sorted({x["db"] for x in R if x["type"] == typ and (typ != "vague" or x["db"] in set(sp["final"]))})
        out += rng.sample(dbs, n)
    return out


def export(tag, run):
    from pipeline import schema_text
    n = OL.export(f"site_propose_{tag}_r{run}", {(db if int(run) < 3 else f"d{i:02d}"): PROMPT.format(db=db if int(run) < 3 else "(name withheld)", schema=schema_text(load_database(db))[0])
                                                 for i, db in enumerate(pilot_dbs())})
    # runs 1 and 2 showed the database name, which in AMBROSIA names the ambiguity (amb__scope_...); runs >= 3 withhold it
    print(n, "jobs written;", "\n".join(OL.bundle(f"site_propose_{tag}_r{run}", 6)))


def export_for(tag, run, dbs, typed=False):
    """Same job for any list of databases; the name is withheld and the id -> database map is saved."""
    from pipeline import schema_text
    ids = {f"d{i:02d}": db for i, db in enumerate(dbs)}
    p = CACHE / f"site_propose_{tag}_ids.json"
    if p.exists():
        assert json.load(open(p)) == ids, "different database list for this tag"
    json.dump(ids, open(p, "w"), indent=1)
    n = OL.export(f"site_propose_{tag}_r{run}", {i: (PROMPT2 if typed else PROMPT).format(db="(name withheld)", schema=schema_text(load_database(db))[0]) for i, db in ids.items()})
    print(n, "jobs written;", "\n".join(OL.bundle(f"site_propose_{tag}_r{run}", 6)))


def answers(tag, run):
    """{database: answer} of one run exported with export_for."""
    ids = json.load(open(CACHE / f"site_propose_{tag}_ids.json"))
    return {ids[k]: v for k, v in OL.collect(f"site_propose_{tag}_r{run}").items() if k in ids}


def to_sites(db, ans):
    """LLM answer -> site dicts in the format of site_verify / gold_coverage (names follow our conventions)."""
    low = {k.lower(): k for k in db.columns}; tabs = {t.lower(): t for t in db.tables}
    out = []
    raw = []
    for s in ans.get("sites", []):                                    # a cut-off named on several columns is one site per column
        its = [str(i).strip() for i in s.get("items", [])]
        if s.get("type") == "cutoff" and len(its) >= 2 and all("." in i for i in its):
            raw += [dict(s, items=[i]) for i in its]
        else:
            raw.append(s)
    for s in raw:
        items = [str(i).strip() for i in s.get("items", [])]
        m = [low.get(i.lower()) or tabs.get(i.lower()) for i in items]
        if not m or any(x is None for x in m):
            out.append(dict(source="llm", kind="?", name="invalid items", members=[], typ=s.get("type"), cue=s.get("cue")))
            continue
        t = s.get("type")
        if t == "scope" and len(m) == 3 and all("." not in x for x in m):
            d = dict(kind="O", slot="group", name=f"every {m[0]} or {m[1]}, through {m[2]}")
        elif t == "attachment" and len(m) == 1 and "." in m[0]:
            d = dict(kind="O", slot="filter", name=f"kinds of {m[0].split('.')[0]} by {m[0].split('.')[1]}")
        elif t == "attachment" and len(m) >= 2:
            d = dict(kind="O", slot="filter", name='condition on "x" over several tables')
            m = [x if "." in x else next(c for c in db.columns if c.split(".")[0] == x) for x in m]
        elif t == "element":
            d = dict(kind="E", slot="any", name='"' + str(s.get("cue", ""))[:30] + '"')
        elif t == "count" and len(m) == 2 and all("." not in x for x in m):
            d = dict(kind="O", slot="aggregate", name=f"{m[0]} - {m[1]}")
        elif t == "cutoff" and len(m) == 1 and "." in m[0]:
            d = dict(kind="X", slot="filter", name=f"cut-off on {m[0]}")
        elif t == "cutoff" and len(m) == 2 and all("." not in x for x in m):
            d = dict(kind="X", slot="filter", name=f"cut-off on the number of {m[0]} per {m[1]}")
        elif t == "either_both" and len(m) >= 1:
            m = [m[0].split(".")[0]]
            d = dict(kind="O", slot="filter", name=f"two named values in {m[0]}")
        elif t == "stored" and len(m) >= 1 and "." in m[0]:
            d = dict(kind="O", slot="aggregate", name=f"stored {m[0]}")
        else:
            d = dict(kind="O", slot="other", name="other: " + str(s.get("cue", ""))[:40])
        out.append(dict(d, source="llm", members=m, typ=t, cue=s.get("cue"), raw=s))
    return out


def key(s):
    n = s["name"]
    if n.startswith("every "):
        return ("scope", frozenset(s["members"][:2]), s["members"][2])
    if n.startswith("kinds of") or n.startswith("condition on"):
        return ("attachment", frozenset(x.split(".")[0] for x in s["members"]))
    if n.startswith("cut-off on the number of "):
        return ("cutoff on a count", frozenset(s["members"][:2]))
    if n.startswith("cut-off on ") and s["members"]:
        return ("cutoff", s["members"][0] if "time between" not in n else frozenset(s["members"]))
    if n.startswith("two named values in "):
        return ("either_both", s["members"][0])
    if n.startswith("several named ") and len(s["members"]) == 3:        # the same question over a linking table
        return ("either_both", s["members"][2])
    if n.startswith("stored ") and s["members"]:
        return ("stored", s["members"][0])
    if s.get("slot") == "aggregate" and " - " in n and len(s["members"]) == 2:
        return ("count", frozenset(s["members"]))
    return None


def same_site(a, b):
    """Two sites describe the same ambiguity: same scope / attachment structure, or element sites sharing two readings."""
    ka, kb = key(a), key(b)
    if ka or kb:
        return ka is not None and kb is not None and ka[0] == kb[0] and (ka == kb or ka[0] == "attachment" and ka[1] & kb[1])
    ea = a["source"] == "group" or a["name"].startswith('"'); eb = b["source"] == "group" or b["name"].startswith('"')
    return ea and eb and len(set(a["members"]) & set(b["members"])) >= 2


def score(tag):
    runs = sorted(p.name for p in OL.ROOT.glob(f"site_propose_{tag}_r*"))
    ids = {f"d{i:02d}": db for i, db in enumerate(pilot_dbs())}
    ans = {r: {ids.get(k, k): v for k, v in OL.collect(r).items()} for r in runs}
    rows = [r for r in csv.DictReader(open(A.SRC / "data" / "ambrosia.csv")) if r["split"] == "test" and r["is_ambiguous"] == "True"]
    tot = collections.Counter(); per = []
    for name in pilot_dbs():
        db = load_database(name)
        con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True); con.text_factory = lambda b: b.decode("utf-8", "replace")
        lists = {"ours": [dict(s, outcome=SV.check(con, db, s)[0]) for s in SV.sites(name, db)]}
        for r in runs:
            if name in ans[r]:
                lists[r[-2:]] = [dict(s, outcome=SV.check(con, db, s)[0] if s["members"] else "invalid") for s in to_sites(db, ans[r][name])]
        if len(lists) > 1:
            u = []
            for k in [k for k in lists if k != "ours"]:
                u += [s for s in lists[k] if s["members"] and not any(same_site(s, t) for t in u)]
            lists["llm, runs merged"] = u
        gold = [(r, [g.strip() for g in r["gold_queries"].split("\n\n") if g.strip()]) for r in rows if A.db_name(r["db_file"]) == name]
        gold = [(r, g) for r, g in gold if len(g) > 1]
        for k, ss in lists.items():
            ok = [s for s in ss if s["outcome"] not in ("same", "empty", "invalid")]
            tot[k, "db"] += 1; tot[k, "sites"] += len(ss); tot[k, "pass"] += len(ok); tot[k, "invalid"] += sum(s["outcome"] == "invalid" for s in ss)
            tot[k, "gold"] += len(gold); tot[k, "cov"] += sum(bool(G.covering(r, g, ss)) for r, g in gold); tot[k, "covv"] += sum(bool(G.covering(r, g, ok)) for r, g in gold)
        if "r1" in lists and "r2" in lists:
            v = {k: [s for s in lists[k] if s["outcome"] not in ("same", "empty", "invalid")] for k in ("ours", "r1", "r2")}
            both = sum(any(same_site(s, t) for t in v["r2"]) for s in v["r1"])
            o1 = sum(any(same_site(s, t) for t in v["r1"]) for s in v["ours"]); l1 = sum(any(same_site(s, t) for t in v["ours"]) for s in v["r1"])
            per.append(dict(db=name, ours=len(v["ours"]), r1=len(v["r1"]), r2=len(v["r2"]), r1_in_r2=both, r1_in_ours=l1, ours_in_r1=o1,
                            cov=sum(bool(G.covering(r, g, v["ours"])) for r, g in gold) / max(len(gold), 1)))
    for k in sorted({k for k, _ in tot}):
        d = tot[k, "db"]
        print(f"{k:18s} dbs {d:2d} | sites/db {tot[k, 'sites'] / d:5.1f} | invalid {tot[k, 'invalid']:3d} | pass execution {100 * tot[k, 'pass'] / max(tot[k, 'sites'], 1):3.0f}% "
              f"| gold covered {tot[k, 'cov']}/{tot[k, 'gold']} ({100 * tot[k, 'cov'] / max(tot[k, 'gold'], 1):.0f}%) | covered by sites that pass {100 * tot[k, 'covv'] / max(tot[k, 'gold'], 1):.0f}%")
    if per:
        print("\nper database (sites that pass execution): share of the LLM's sites that our pipeline also has = estimate of our coverage")
        for p in per:
            print(f"  {p['db'][:44]:44s} ours {p['ours']:3d} llm {p['r1']:3d}/{p['r2']:3d} | llm sites also ours {p['r1_in_ours']:3d} ({100 * p['r1_in_ours'] / max(p['r1'], 1):3.0f}%) "
                  f"| r1 also in r2 {100 * p['r1_in_r2'] / max(p['r1'], 1):3.0f}% | gold coverage of ours {100 * p['cov']:.0f}%")
        json.dump(per, open(CACHE / f"site_propose_{tag}.json", "w"))


if __name__ == "__main__":
    export(sys.argv[2], sys.argv[3]) if sys.argv[1] == "export" else score(sys.argv[2])
