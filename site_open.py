"""Open-proposal step of the offline stage, and its test.

The rule and word-group steps list the sites of a database.  Then an LLM that does not see that list proposes sites
on its own (site_propose.py).  A proposed site is kept when its items exist in the schema, it is not one of our
sites already, and its readings give different results (site_verify.py).

    python site_open.py recover pilot        # pilot databases: do sites added later (related.py) close the judged gaps?
    python site_open.py new <tag> <run>      # the proposed sites that are new and pass the execution check
    python site_open.py match <tag> <run>    # jobs: do the new sites cover the questions that had no site? (task cover_match_open_<tag>)
    python site_open.py score <tag> <run>    # coverage before and after the open-proposal step
"""
import collections, json, sqlite3, sys
import offline_llm as OL, site_coverage as SC, site_propose as P, site_verify as SV
from base_intents import load_database
from vector_index import CACHE

BAD = ("same", "empty", "invalid")


def _con(db):
    con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    return con


def recover(tag):
    """Judged pool of the pilot: valid sites (judged real, pass execution) that our verified list missed.
    How many of them does the current list contain (after steps that were not run before the judging)?"""
    S = json.load(open(CACHE / f"site_judge_{tag}_sites.json")); A = OL.collect(f"site_judge_{tag}")
    tot = collections.Counter(); left = collections.Counter()
    for i, (name, ss) in enumerate(S.items()):
        a = A.get(f"d{i:02d}")
        if not a:
            continue
        db = load_database(name); con = _con(db)
        root = {}
        for j, s in enumerate(ss):
            v = a.get(str(j + 1), {}); d = v.get("dup"); s["real"] = bool(v.get("real"))
            root[j] = root.get(int(d) - 1, int(d) - 1) if isinstance(d, (int, str)) and str(d).isdigit() and 0 < int(d) <= j else j
        ok = lambda s: s["real"] and s["outcome"] not in BAD
        valid = {root[j] for j, s in enumerate(ss) if ok(s)}
        have = {root[j] for j, s in enumerate(ss) if ok(s) and s["src"] == "ours"}
        old = {(s["name"], tuple(s["members"])) for s in ss if s["src"] == "ours"}
        new = [s for s in SV.sites(name, db) if (s["name"], tuple(s["members"])) not in old]
        new = [s for s in new if SV.check(con, db, s)[0] not in BAD]
        got = set()
        for r in valid - have:
            mem = [s for j, s in enumerate(ss) if root[j] == r and ok(s)]
            if any(P.same_site(m, n) for m in mem for n in new):
                got.add(r)
            else:
                left[mem[0].get("typ") or "?"] += 1
        tot["valid"] += len(valid); tot["have"] += len(have); tot["new"] += len(new); tot["got"] += len(got); tot["db"] += 1
    print(f"{tot['db']} databases | valid sites in the pool {tot['valid']} | ours before {tot['have']} ({100 * tot['have'] / tot['valid']:.0f}%) "
          f"| sites added since {tot['new']} | missed sites they recover {tot['got']} | ours now {tot['have'] + tot['got']} ({100 * (tot['have'] + tot['got']) / tot['valid']:.0f}%)")
    print("still missed, by proposer type:", dict(left))


def new_sites(tag, run):
    """{db: [proposed site, with text]}: valid items, not one of our sites, passes execution.  `run` may name several
    runs ("2,3"): they are added one after the other, and the count of sites each run adds is printed (saturation)."""
    runs = str(run).split(","); out = {}; c = collections.Counter(); typ = collections.Counter()
    A = [P.answers(tag, r) for r in runs]
    for name in A[0]:
        db = load_database(name); con = _con(db)
        ours = SV.sites(name, db); keep = []
        for k, ans in enumerate(A):
            a = ans.get(name) or {}
            for s in P.to_sites(db, a):
                raw = s.pop("raw", {}); t = s.get("typ") or "?"
                c["proposed"] += 1; typ[t, "proposed"] += 1
                if not s["members"]:
                    c["invalid items"] += 1; continue
                if any(P.same_site(s, x) for x in ours):
                    c["already ours"] += 1; typ[t, "ours"] += 1; continue
                if any(P.same_site(s, x) for x in keep):
                    c["duplicate of a kept one"] += 1; continue
                o = SV.check(con, db, s)[0]
                if o in BAD:
                    c["fails execution: " + o] += 1; typ[t, "fails"] += 1; continue
                c["kept"] += 1; typ[t, "kept"] += 1; c["kept, check " + o] += 1; c[f"kept, added by run {runs[k]}"] += 1
                keep.append(dict(s, outcome=o, run=runs[k], text=f'{t}: wording "{raw.get("cue")}" | items: {", ".join(s["members"])} | readings: {" / ".join(map(str, raw.get("readings", [])))}'))
        out[name] = keep; c["db"] += 1; c["ours"] += len(ours)
    d = max(c["db"], 1)
    print(f"{c['db']} databases | our sites/db {c['ours'] / d:.1f} | proposed/db {c['proposed'] / d:.1f} | kept (new, pass)/db {c['kept'] / d:.1f}")
    print({k: v for k, v in sorted(c.items()) if k not in ("db", "ours")})
    print("by proposed type: proposed / already ours / fails execution / kept")
    for t in sorted({t for t, _ in typ}):
        print(f"  {t:12s} {typ[t, 'proposed']:4d} {typ[t, 'ours']:4d} ({100 * typ[t, 'ours'] / max(typ[t, 'proposed'], 1):3.0f}%) {typ[t, 'fails']:4d} {typ[t, 'kept']:4d}")
    return out


def _open_questions(tag):
    """{db: [(index among the db's ambiguous questions, question row)]} for questions without a site so far."""
    R = json.load(open(CACHE / f"cover_result_{tag}.json")); by = collections.defaultdict(list)
    for r in R:
        if r["label"]:
            by[r["db"]].append(r)
    return {db: [(i, r) for i, r in enumerate(rs) if r["site"] is None] for db, rs in by.items()}, by


def match(tag, run):
    from pipeline import schema_text
    N = new_sites(tag, run); todo, _ = _open_questions(tag)
    json.dump(N, open(CACHE / f"site_open_{tag}_r{run}.json", "w"), indent=1)
    jobs = {}
    ids = {v: k for k, v in json.load(open(CACHE / f"site_propose_{tag}_ids.json")).items()}
    for db, qs in todo.items():
        if qs and N.get(db):
            jobs[ids[db]] = SC.MATCH.format(db="(name withheld)", schema=schema_text(load_database(db))[0],
                                            sites="\n".join(f"{i + 1}. {s['text']}" for i, s in enumerate(N[db])),
                                            qs="\n".join(f"{j + 1}. [{r['kind']}] {r['q']}\n   readings: " + " ; ".join(r["readings"]) for j, (_, r) in enumerate(qs)))
    print(OL.export(f"cover_match_open_{tag}_r{run}", jobs), "jobs;", sum(len(q) for q in todo.values()), "questions without a site;", "\n".join(OL.bundle(f"cover_match_open_{tag}_r{run}", 6)))


def score(tag, run):
    N = json.load(open(CACHE / f"site_open_{tag}_r{run}.json")); todo, by = _open_questions(tag)
    ids = {v: k for k, v in json.load(open(CACHE / f"site_propose_{tag}_ids.json")).items()}
    M = OL.collect(f"cover_match_open_{tag}_r{run}")
    tot = collections.Counter(); used = collections.Counter()
    for db, rs in by.items():
        for r in rs:
            tot[r["kind"], "n"] += 1; tot[r["kind"], "before"] += r["site"] is not None
        for j, (i, r) in enumerate(todo[db]):
            s = ((M.get(ids[db]) or {}).get(str(j + 1)) or {}).get("site")
            if isinstance(s, int) and 1 <= s <= len(N.get(db, [])):
                tot[r["kind"], "gain"] += 1; used[N[db][s - 1].get("typ")] += 1; used["from run " + str(N[db][s - 1].get("run"))] += 1
                print(f"  + [{r['kind']}] {r['q'][:90]}\n      <- {N[db][s - 1]['text'][:150]}")
            else:
                print(f"  - [{r['kind']}] {r['q'][:90]} | {' ; '.join(r['readings'])[:120]}")
    for k in ("E", "O", "X"):
        n, b, g = tot[k, "n"], tot[k, "before"], tot[k, "gain"]
        print(f"{k}: {b}/{n} ({100 * b / n:.0f}%) -> {b + g}/{n} ({100 * (b + g) / n:.0f}%)")
    n = sum(tot[k, "n"] for k in "EOX"); b = sum(tot[k, "before"] for k in "EOX"); g = sum(tot[k, "gain"] for k in "EOX")
    print(f"all: {b}/{n} ({100 * b / n:.0f}%) -> {b + g}/{n} ({100 * (b + g) / n:.0f}%) | new sites per database {sum(len(v) for v in N.values()) / len(N):.1f} | covering sites by type {dict(used)}")


def judge_export(tag, run):
    """Blind judging of the new sites, mixed with as many of our own verified sites (task site_judge_open_<tag>_r<run>)."""
    import random, site_judge as SJ, triggers as TR, verify3 as V3
    from pipeline import schema_text
    N = json.load(open(CACHE / f"site_open_{tag}_r{run}.json")); ids = {v: k for k, v in json.load(open(CACHE / f"site_propose_{tag}_ids.json")).items()}
    pool, jobs = {}, {}
    for name, new in N.items():
        db = load_database(name); con = _con(db); ours = []
        for g in V3.judged(name) if (CACHE / f"groups_verify3_{name}.json").exists() else []:
            ours.append(dict(source="group", kind=g["kind"], name=g.get("word") or "", members=g["members"],
                             text=f'wording: {", ".join([g.get("word") or ""] + g.get("phrases", [])[:3])} | competing: {" / ".join(g["members"])}'))
        for t in TR.triggers(db):
            ours.append(dict(source="rule", kind=t["kind"], slot=t["slot"], name=t["name"], members=t["elements"], text=f'wording: {t["name"]} | competing: {" / ".join(t["readings"])}'))
        ours = [dict(s, src="ours") for s in ours if SV.check(con, db, s)[0] not in BAD]
        rng = random.Random(0)
        ss = [dict(s, src="new") for s in new] + rng.sample(ours, min(len(ours), max(len(new), 4)))
        rng.shuffle(ss); pool[name] = ss
        jobs[ids[name]] = SJ.PROMPT.format(schema=schema_text(db)[0], items="\n".join(f"{j + 1}. {s['text']}" for j, s in enumerate(ss)))
    json.dump(pool, open(CACHE / f"site_judge_open_{tag}_r{run}.json", "w"))
    print(OL.export(f"site_judge_open_{tag}_r{run}", jobs), "jobs,", sum(len(v) for v in pool.values()), "sites;", "\n".join(OL.bundle(f"site_judge_open_{tag}_r{run}", 6)))


def judge_score(tag, run):
    pool = json.load(open(CACHE / f"site_judge_open_{tag}_r{run}.json")); ids = {v: k for k, v in json.load(open(CACHE / f"site_propose_{tag}_ids.json")).items()}
    A = OL.collect(f"site_judge_open_{tag}_r{run}"); c = collections.Counter(); why = collections.defaultdict(collections.Counter)
    for name, ss in pool.items():
        a = A.get(ids[name]) or {}
        for j, s in enumerate(ss):
            v = a.get(str(j + 1)) or {}
            k = s["src"] if s["src"] == "ours" else "new, " + ("checked" if s.get("outcome") == "different" else "unchecked")
            for kk in (k, s["src"] + ", all", "new, type " + str(s.get("typ")) if s["src"] == "new" else None):
                if kk:
                    c[kk, "n"] += 1; c[kk, "real"] += bool(v.get("real")); c[kk, "dup"] += v.get("dup") is not None
            why[s["src"]][v.get("why")] += 1
    for k in sorted({k for k, _ in c}):
        print(f"{k:28s} n {c[k, 'n']:3d} | judged real {100 * c[k, 'real'] / c[k, 'n']:3.0f}% | marked duplicate of another {c[k, 'dup']:3d}")
    print({k: dict(v) for k, v in why.items()})


if __name__ == "__main__":
    {"recover": lambda: recover(sys.argv[2]), "new": lambda: new_sites(sys.argv[2], sys.argv[3]), "match": lambda: match(sys.argv[2], sys.argv[3]),
     "score": lambda: score(sys.argv[2], sys.argv[3]), "judge": lambda: judge_export(sys.argv[2], sys.argv[3]), "judged": lambda: judge_score(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
