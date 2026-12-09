"""A large model at query time with the intent space as context.  (offline jobs through subagents; pilot)

Baseline (baseline_llm.py): schema + question -> ambiguous or not.  Here the same, plus the CANDIDATE DECISIONS of the
question: the exclusive groups of the database that the small detector says the question may touch
    rule groups with P(open) >= 0.1 (at most 4), word groups it touches (P(not none) >= 0.5) with strength >= 0.3 (at most 3)
each with its readings.  The detector's own verdict is not shown.

    JOINT_TAG=<tag> python llm_space.py export <model> [questions per kind=150]   # task llm_space_<model>, 10 questions per job
    JOINT_TAG=<tag> python llm_space.py score <model>
Questions: a random sample of the AMBROSIA questions of baseline_llm2 ("amb": structure, "ambv": word meaning); a question
and its rewrites never share a job.  The comparison uses the stored baseline answers on the same questions (those jobs held
about 2 questions of one database, these hold 10 questions of different databases).
"""
import collections, json, random, sys
import numpy as np
import ambiguity_score as S, baseline_llm2 as B, curve as C, offline_llm as OL, precise_compare as PC, triggers as TR
from base_intents import load_database

PER = 10
PROMPT = """You are a careful data analyst. Users who cannot see the schema ask questions about databases.
For each question decide whether it is AMBIGUOUS: it has two or more readings that a reasonable user
could intend, the readings give different SQL results on this database, and the wording does not select
one of them. The ambiguity can be about which column, table or relationship is meant; about how the same
things combine (for example each one separately or common to all, or what a modifier attaches to); or
about an unstated cut-off for a vague word. A question with one clearly dominant reading is not
ambiguous. Judge every question on its own.

With each question you get CANDIDATE DECISIONS: places in its database where a query can go two or more ways,
found by an offline analysis, that this question may touch. They are a checklist, not a verdict: most
questions leave none of their candidates open, and a question can be ambiguous in a way that is not listed.

{items}

Return JSON only, one entry per question number:
{{"1": {{"a": true or false, "d": letter of the candidate that is left open, or null}}, ...}}"""


def candidates(f):
    rs = sorted((t for t in TR.current(f) if t["open"] >= .1), key=lambda t: -t["open"])[:4]
    out = [f"{t['name']}: " + "  OR  ".join(map(str, t["readings"])) for t in rs]
    gs = sorted(((s["open"], g) for g, s in zip(f["groups"], C.all_groups(f)) if g["pr"] >= .5 and s["strength"] >= .3), key=lambda x: -x[0])[:3]
    return out + ["one word could mean any of: " + "  OR  ".join(g["members"]) for _, g in gs]


def items(n=150):
    F = PC.test_feats(); V = {(x["db"], x["q"]): x for x in PC.DE.feats("ambrosia-test")}; out = []
    for tag, get in (("amb", lambda db, q: F.get((db, q))), ("ambv", lambda db, q: V.get((db, q)))):
        it = [(tag, db, q, bool(y), get(db, q)) for _, db, q, y in B.items(tag)]; it = [x for x in it if x[4] is not None]
        out += random.Random(0).sample(it, min(n, len(it)))
    return out


def jobs(n=150):
    from pipeline import schema_text
    it = sorted(items(n), key=lambda x: (x[1], x[2])); k = (len(it) + PER - 1) // PER; J = collections.defaultdict(list)
    for i, x in enumerate(it):
        J[f"j{i % k:03d}"].append(x)
    out, sch = {}, {}
    for key, xs in J.items():
        txt = []
        for qi, (tag, db, q, y, f) in enumerate(xs):
            if db not in sch:
                sch[db] = schema_text(load_database(db))[0]
            cs = candidates(f)
            txt.append(f"=== {qi + 1}. Database: {db}\nSchema (table: column (type) [sample values]):\n{sch[db]}\nQUESTION: {q}\nCANDIDATE DECISIONS:\n" +
                       ("\n".join(f"  {chr(97 + j)}) {c}" for j, c in enumerate(cs)) or "  (none)"))
        out[key] = (PROMPT.format(items="\n\n".join(txt)), xs)
    return out


def export(model, n="150"):
    J = jobs(int(n)); print(OL.export(f"llm_space_{model}", {k: p for k, (p, _) in J.items()}), "jobs;", sum(len(x) for _, x in J.values()), "questions;",
                           sum(len(p) for p, _ in J.values()) // 4, "prompt tokens (approx.)")


def score(model, n="150"):
    A = OL.collect(f"llm_space_{model}"); base = {t: B.answers(t, model + "_sep") for t in ("amb", "ambv")}
    if not base["amb"]:                                   # Sonnet on the structure questions: task baseline_v1 (already separated)
        base["amb"] = B.answers("amb", model)
    rows = []
    for k, (_, xs) in jobs(int(n)).items():
        a = A.get(k) or {}
        for qi, (tag, db, q, y, f) in enumerate(xs):
            v = a.get(str(qi + 1)); b = next((val for (s, d, qq), val in base[tag].items() if d == db and qq == q), None)
            rows.append(dict(tag=tag, y=y, space=None if not isinstance(v, dict) else bool(v.get("a")), base=b, ours=S.score(f) >= .5, cand=len(candidates(f))))
    def f1(rs, key):
        rs = [r for r in rs if r[key] is not None]; y = np.array([r["y"] for r in rs]); h = np.array([bool(r[key]) for r in rs])
        tp = (y & h).sum(); p = tp / max(h.sum(), 1); r = tp / max(y.sum(), 1); return f"{200 * p * r / max(p + r, 1e-9):5.1f} ({100 * p:3.0f}/{100 * r:3.0f}) n {len(rs)}"
    print(f"detector {PC.DE.TAG}, LLM {model}; F1 (P/R); candidates per question {np.mean([r['cand'] for r in rows]):.2f}")
    for name, tag in (("structure", "amb"), ("word meaning", "ambv"), ("both", None)):
        rs = [r for r in rows if tag in (None, r["tag"]) and r["space"] is not None]
        print(f"   {name:13s} detector only {f1(rs, 'ours')} | LLM, schema + question {f1(rs, 'base')} | LLM + candidate decisions {f1(rs, 'space')}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
