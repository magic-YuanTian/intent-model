"""Teacher labels on natural questions: (question, exclusive group) pairs the online model is unsure about, judged offline.

Natural questions are the Spider questions of the training databases (real_group_labels.pkl; never BIRD dev, AMBROSIA or AmbiQT
test).  The online model scores every group of the database for every question; pairs are sampled by what the model does
(fires, near the rule, far from it) and an offline LLM gives each pair one label: none / named / open.

    JOINT_TAG=<tag> python distill.py cand <n databases> [seed]   # GPU: model scores -> .cache/distill_cand_<TAG>.pkl
    JOINT_TAG=<tag> python distill.py export [pairs per job]      # task distill_<TAG>: one job per database
    JOINT_TAG=<tag> python distill.py ingest                      # -> .cache/distill_<TAG>_pairs.json, agreement with the model
"""
import collections, json, pickle, random, sys
import numpy as np
import precise_compare as PC

FE, D, DE = PC.FE, PC.D, PC.DE
CACHE = FE.CACHE
CAND = CACHE / f"distill_cand_{DE.TAG}.pkl"
TASK = f"distill_{DE.TAG}"
LABEL = {"none": 0, "named": 1, "open": 2}
PROMPT = """You are labelling training data for a detector of ambiguous text-to-SQL questions.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}

A DECISION is one choice a query over this database has to make, with two or more exclusive readings that return different
results.  It is written either as
  "columns: a | b ; words: ..."   the same word can mean any one of these columns or tables, or
  "O|E|X slot: name ; readings: r0 | r1"   a structural choice (count rows or distinct things, each one or all in common, ...).

For each numbered item you get a user question, the reference SQL the benchmark stores for it, and one decision.  Give one label:
  "none"   the question does not involve this decision: answering it never has to choose between these readings;
  "named"  the question involves the decision and its wording (or plain common sense) settles the reading: a careful analyst
           would not ask back;
  "open"   the question involves the decision and at least two of the readings are reasonable for this wording and would give
           different results: a careful analyst would ask back or have to guess.
The reference SQL shows one accepted reading.  It does not make a question "named": judge the wording.  Be strict with "open":
a reading that no reasonable user would mean does not count.

Items:
{items}

Return JSON only, one entry per item:
{{"1": {{"label": "none" | "named" | "open", "why": "at most 12 words"}}, "2": ...}}"""


def cand(n_db="20", seed="0"):
    import curve as C
    R = pickle.load(open(CACHE / "real_group_labels.pkl", "rb")); by = collections.defaultdict(dict)
    for r in R:
        by[r["db"]][r["q"]] = r["sql"]
    P = json.load(open(CACHE / "group_probes.json")); rng = random.Random(int(seed))
    dbs = sorted(d for d in by if d in P); rng.shuffle(dbs); out = pickle.load(open(CAND, "rb")) if CAND.exists() else {}
    for db in dbs[:int(n_db)]:
        if db in out:
            continue
        qs = sorted(by[db]); d = D.Detector(db); rows = []
        for q, f in zip(qs, d.features(qs)):
            for g, s, x in zip(d.groups, C.all_groups(f), f["groups"]):
                if s["strength"] >= .5:                                       # weak groups cannot fire
                    rows.append(dict(q=q, sql=by[db][q], text=g["text"], score=float(min(s["open"], s["strength"])), src="word group", key="|".join(g["members"])))
            for t, x in zip(d.triggers, f["triggers"]):
                rows.append(dict(q=q, sql=by[db][q], text=t["text"], score=float(x["open"]), src="rule", key=t["name"]))
        out[db] = rows; pickle.dump(out, open(CAND, "wb"))
        print(db, len(qs), "questions", len(rows), "pairs", sum(r["score"] >= .5 for r in rows), "fire", flush=True)


def pick(rows, n, rng):
    """n pairs of one database: half where the model fires, a quarter near the rule, a quarter far; spread over questions and groups."""
    out = []; used = collections.Counter()
    for lo, hi, k in ((.5, 1.01, n // 2), (.15, .5, n // 4), (-1, .15, n - n // 2 - n // 4)):
        pool = [r for r in rows if lo <= r["score"] < hi]; rng.shuffle(pool)
        pool.sort(key=lambda r: used[r["q"]] + used[r["key"]])               # stable: shuffled order inside equal counts
        for r in pool:
            if k and used[r["q"]] < 2 and used[r["key"]] < 3:
                out.append(r); used[r["q"]] += 1; used[r["key"]] += 1; k -= 1
    rng.shuffle(out)
    return out


def export(per="24"):
    import offline_llm as OL
    from base_intents import load_database
    from pipeline import schema_text
    C_ = pickle.load(open(CAND, "rb")); sel_p = CACHE / f"distill_{DE.TAG}_selected.json"
    sel = json.load(open(sel_p)) if sel_p.exists() else {}; jobs = {}
    for db, rows in C_.items():
        if db in sel:
            continue
        sel[db] = pick(rows, int(per), random.Random(db))
        items = "\n".join(f"{i + 1}. question: {r['q']}\n   reference SQL: {r['sql']}\n   decision: {r['text']}" for i, r in enumerate(sel[db]))
        jobs[db] = PROMPT.format(db=db, schema=schema_text(load_database(db))[0], items=items)
    json.dump(sel, open(sel_p, "w"), indent=1)
    print(OL.export(TASK, jobs), "jobs,", sum(len(sel[d]) for d in jobs), "pairs,", sum(map(len, jobs.values())) // 4, "prompt tokens (approx.)")


def ingest():
    import offline_llm as OL
    sel = json.load(open(CACHE / f"distill_{DE.TAG}_selected.json")); A = OL.collect(TASK); out = []; c = collections.Counter()
    for db, rows in sel.items():
        for i, r in enumerate(rows):
            lab = ((A.get(db) or {}).get(str(i + 1)) or {}).get("label")
            if lab not in LABEL:
                continue
            out.append(dict(r, db=db, label=lab))
            c["fires" if r["score"] >= .5 else "near" if r["score"] >= .15 else "far", lab] += 1; c[r["src"], r["score"] >= .5, lab] += 1
    json.dump(out, open(CACHE / f"distill_{DE.TAG}_labels.json", "w"), indent=1)
    json.dump([[r["q"], r["text"], LABEL[r["label"]]] for r in out], open(CACHE / f"distill_{DE.TAG}_pairs.json", "w"))
    print(len(out), "pairs labelled in", len({r["db"] for r in out}), "databases")
    print(f"{'model':22s} {'n':>5s} {'none':>6s} {'named':>6s} {'open':>6s}")
    for k in ("fires", "near", "far"):
        n = sum(c[k, l] for l in LABEL)
        if n:
            print(f"{k:22s} {n:5d} " + " ".join(f"{100 * c[k, l] / n:5.0f}%" for l in LABEL))
    for s in ("word group", "rule"):
        n = sum(c[s, True, l] for l in LABEL)
        if n:
            print(f"{'fires, ' + s:22s} {n:5d} " + " ".join(f"{100 * c[s, True, l] / n:5.0f}%" for l in LABEL))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
