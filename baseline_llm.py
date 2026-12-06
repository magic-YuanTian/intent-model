"""LLM baseline for ambiguity detection: an LLM sees the schema and the question and says ambiguous or not.
Run offline through subagents (offline_llm.py); our detector is scored on the same questions.

    python baseline_llm.py export <tag>     # tag "v1": 50 + 50 AMBROSIA scope / attachment test DBs, generated test set
    python baseline_llm.py score <tag>      # tag "gen2": the second generated test set (trigdata_test2)

Questions of one database are spread over PARTS annotators, so an ambiguous question and its
disambiguated rewrites are never judged side by side.
"""
import collections, hashlib, json, random, sys
import numpy as np
import offline_llm as OL
from vector_index import CACHE

PARTS, PER_FILE = 4, 45
PROMPT = """You are a careful data analyst. A user who cannot see the schema asks questions about this database.
For each question decide whether it is AMBIGUOUS: it has two or more readings that a reasonable user
could intend, the readings give different SQL results on this database, and the wording does not select
one of them. The ambiguity can be about which column, table or relationship is meant; about how the same
things combine (for example each one separately or common to all, or what a modifier attaches to); or
about an unstated cut-off for a vague word. A question with one clearly dominant reading is not
ambiguous. Judge every question on its own.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}

Questions:
{qs}

Return JSON only, one entry per question number: {{"1": {{"a": true or false, "p": probability from 0 to 1 that it is ambiguous}}, ...}}"""


def items(tag):
    """[(set name, db, question, label)]"""
    out = []
    if tag == "v1":
        import ambrosia as A
        rows = A.test_rows(types=("scope", "attachment"), split="test")
        for typ in ("scope", "attachment"):
            dbs = sorted({r["db"] for r in rows if r["ambig_type"] == typ}); random.Random(0).shuffle(dbs)
            keep = set(dbs[:50])
            out += [(typ, r["db"], r["question"], bool(r["label"])) for r in rows if r["ambig_type"] == typ and r["db"] in keep]
    for name, f in (("generated", "trigdata_test.json"),) if tag == "v1" else (("generated2", "trigdata_test2.json"),):
        out += [(name + ":" + (r["kind"] or "-"), r["db"], r["q"], r["label"] == "open") for r in json.load(open(CACHE / f))]
    return out


def jobs(tag):
    """{job id: (db, [questions])}; the i-th question of a database goes to part (hash(db) + i) % PARTS."""
    by = collections.defaultdict(list)
    for _, db, q, _ in items(tag):
        if q not in by[db]:
            by[db].append(q)
    out = {}
    for db, qs in by.items():
        h = int(hashlib.md5(db.encode()).hexdigest(), 16)
        for i, q in enumerate(qs):
            out.setdefault(f"p{(h + i) % PARTS}__{db}", (db, []))[1].append(q)
    return out


def export(tag):
    from base_intents import load_database
    from pipeline import schema_text
    task = f"baseline_{tag}"
    J = jobs(tag)
    sch = {}
    pr = {}
    for k, (db, qs) in J.items():
        if db not in sch:
            sch[db] = schema_text(load_database(db))[0]
        pr[k] = PROMPT.format(db=db, schema=sch[db], qs="\n".join(f"{i + 1}. {q}" for i, q in enumerate(qs)))
    OL.export(task, pr)
    d = OL.ROOT / task / "bundles"; d.mkdir(exist_ok=True)
    for p in range(PARTS):
        ks = sorted(k for k in pr if k.startswith(f"p{p}__"))
        random.Random(p).shuffle(ks)
        for i in range(0, len(ks), PER_FILE):
            f = d / f"part{p}_{i // PER_FILE}.in.json"
            json.dump({"jobs": [{"id": k, "prompt": pr[k]} for k in ks[i:i + PER_FILE]]}, open(f, "w"), indent=1)
            print(f, len(ks[i:i + PER_FILE]), "jobs", sum(len(pr[k]) for k in ks[i:i + PER_FILE]) // 4, "tokens")
    print(len(pr), "jobs,", sum(len(v[1]) for v in J.values()), "questions")


def answers(tag):
    ans, J = OL.collect(f"baseline_{tag}"), jobs(tag)
    out = {}
    for k, (db, qs) in J.items():
        a = ans.get(k) or {}
        for i, q in enumerate(qs):
            v = a.get(str(i + 1))
            if isinstance(v, dict) and "a" in v:
                out[(db, q)] = (bool(v["a"]), float(v.get("p", 1.0 if v["a"] else 0.0)))
    return out


def line(name, y, hard, soft):
    import curve as C
    y, hard = np.array(y, bool), np.array(hard, bool)
    tp = (y & hard).sum(); p = tp / max(hard.sum(), 1); r = tp / max(y.sum(), 1)
    print(f"  {name:22s} acc {100 * (y == hard).mean():5.1f} F1 {100 * 2 * p * r / max(p + r, 1e-9):5.1f} P{100 * p:3.0f} R{100 * r:3.0f} AUROC {100 * C.auroc(y, np.array(soft, float)):.1f}")


def score(tag):
    import pickle, detector as D, eval_kinds as EK, detector_eval as DE
    it, B = items(tag), answers(tag)
    F = EK.feats([(db, q) for _, db, q, _ in it])           # computed with the current sites and checkpoint
    sets = collections.defaultdict(list)
    for s, db, q, y in it:
        sets[s.split(":")[0]].append((s, db, q, y))
    for s, rs in sets.items():
        rs = [r for r in rs if (r[1], r[2]) in B]
        print(f"{s}: {len(rs)} questions, {sum(r[3] for r in rs)} ambiguous")
        y = [r[3] for r in rs]
        line("LLM baseline", y, [B[(r[1], r[2])][0] for r in rs], [B[(r[1], r[2])][1] for r in rs])
        if s in EK.CHANNEL:
            z = [max([t["open"] for t in F[(r[1], r[2])]["triggers"] if EK.CHANNEL[s](t)], default=0.0) for r in rs]
            line("ours, matching channel", y, [v >= 0.5 for v in z], z)
        z = [D.score(F[(r[1], r[2])], True) for r in rs]
        line("ours, all channels", y, [v >= 0.5 for v in z], z)
        if s.startswith("generated"):
            for k in "EOX":                               # recall on the open questions of each kind
                sub = [r for r in rs if r[0].endswith(":" + k) and r[3]]
                print(f"  open questions of kind {k}: {len(sub):3d} | LLM finds {100 * np.mean([B[(r[1], r[2])][0] for r in sub]):.0f}%  ours {100 * np.mean([D.score(F[(r[1], r[2])], True) >= 0.5 for r in sub]):.0f}%")


if __name__ == "__main__":
    {"export": export, "score": score}[sys.argv[1]](sys.argv[2])
