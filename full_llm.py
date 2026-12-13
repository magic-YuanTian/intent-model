"""Zero-shot LLM baseline on complete test sets, answered by Claude Code subagents (offline-llm skill).

No prompt contains a database name (AMBROSIA and AmbiQT names reveal the ambiguous word or column).
The instruction is the zero-shot prompt of ext_llm.py / baseline_llm.py.

Sets
    amb440          AMBROSIA re-split used in the literature (440): the authors' dump (CREATE statements and all rows)
    amb3819         AMBROSIA test split (3,819): AMBROSIA's dump of each database (CREATE statements and all rows)
    ambiqt-heldout  AmbiQT, synonymous columns (1,534): schema with three sample values per column
    ambiqt-tables   AmbiQT, synonymous or split tables (2,024): same
Protocol
    AMBROSIA: a question and its clear rewrites never share a context. The k-th question of a database goes to context k,
    a job holds 20 inputs of one context, and one subagent answers jobs of one context only.
    AmbiQT: the questions of one database share a job (schema once, at most 20 questions). They are different Spider
    questions, not rewrites of each other.

    python full_llm.py export <set> <model>      # jobs -> .cache/llm_jobs/full_<set>_<model>/, packed into bundles per context
    python full_llm.py plan <set> <model>        # pending bundles grouped for subagents (one context per subagent)
    python full_llm.py report                    # every set and model with answers, ours and IntentRL-4B on the same questions
"""
import collections, json, os, pickle, random, sys
import numpy as np
import offline_llm as OL
from vector_index import CACHE

PER_JOB, PER_BUNDLE, AGENT_TOKENS = 20, 2, 100_000   # inputs per job, jobs per bundle file, prompt tokens per subagent
SETS = ("amb440", "amb3819", "ambiqt-heldout", "ambiqt-tables", "bird")

ZS_DB = """You are a careful data analyst. A user who cannot see the schema asks questions about this database.
For each question decide whether it is AMBIGUOUS: it has two or more readings that a reasonable user
could intend, the readings give different SQL results on this database, and the wording does not select
one of them. The ambiguity can be about which column, table or relationship is meant; about how the same
things combine (for example each one separately or common to all, or what a modifier attaches to); or
about an unstated cut-off for a vague word. A question with one clearly dominant reading is not
ambiguous. Judge every question on its own.

Schema (table: column (type) [sample values]):
{schema}

Questions:
{qs}

Return JSON only, one entry per question number: {{"1": {{"a": true or false, "p": probability from 0 to 1 that it is ambiguous}}, ...}}"""


def items(s):
    """[dict(id, db, q, y, type, ctx, text)] in a fixed order; text = the database context shown to the LLM."""
    if s == "amb440":
        import ext_llm as L
        return [dict(id=x["id"], db=x["db"], q=x["q"], y=bool(x["y"]), type=x["type"], ctx=x["ctx"], text=x["dump"].strip()) for x in L.questions()]
    if s == "amb3819":
        import ambrosia as A
        R = A.test_rows(types=("scope", "attachment", "vague"), split="test")
        order = list(range(len(R))); random.Random(0).shuffle(order); seen = collections.Counter(); out = []
        for i in order:
            r = R[i]; out.append(dict(id=i, db=r["db"], q=r["question"], y=bool(r["label"]), type=r["ambig_type"], ctx=seen[r["db"]], text=r["db_dump"].strip()))
            seen[r["db"]] += 1
        return out
    if s == "bird":                                       # 132 questions written for 11 BIRD dev databases (E / O / X, or clear)
        import bird_eval as BE
        R = [r for r in BE.rows() if r["src"] == "written"]
        return [dict(id=i, db=r["db"], q=r["q"], y=bool(r["label"]), type=r["kind"] or "clear", ctx=0, text=None) for i, r in enumerate(R)]
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_sets", f"{s}.json")
    if os.path.exists(p):                                # the question list shipped with the repository (Spider-based, CC BY-SA)
        rows = [tuple(r) for r in json.load(open(p))]
    else:
        F = pickle.load(open(CACHE / f"detfeats_EL10_{s}.pkl", "rb"))
        rows = sorted({(f["db"], f["q"], bool(f["label"])) for f in F})
    return [dict(id=i, db=db, q=q, y=y, type=s, ctx=0, text=None) for i, (db, q, y) in enumerate(rows)]


def task(s, model):
    return f"full_{s}_{model}"


def export(s, model):
    import ext_llm as L
    I, t, pr, index = items(s), task(s, model), {}, {}
    if s in ("amb440", "amb3819"):
        by = collections.defaultdict(list)
        for x in I: by[x["ctx"]].append(x)
        for c in sorted(by):
            for j in range(0, len(by[c]), PER_JOB):
                part = by[c][j:j + PER_JOB]; jid = f"c{c:02d}_{j // PER_JOB:03d}"
                pr[jid] = L.ZS.format(inputs="\n\n".join(f"### Input {i + 1}\nDatabase:\n{x['text']}\nQuestion: {x['q']}" for i, x in enumerate(part)))
                index[jid] = [x["id"] for x in part]
    else:
        from base_intents import load_database
        from pipeline import schema_text
        by = collections.defaultdict(list)
        for x in I: by[x["db"]].append(x)
        for k, db in enumerate(sorted(by)):
            sch = schema_text(load_database(db))[0]
            for j in range(0, len(by[db]), PER_JOB):
                part = by[db][j:j + PER_JOB]; jid = f"c00_d{k:03d}_{j // PER_JOB:02d}"
                pr[jid] = ZS_DB.format(schema=sch, qs="\n".join(f"{i + 1}. {x['q']}" for i, x in enumerate(part)))
                index[jid] = [x["id"] for x in part]
    for jid, p in pr.items():
        assert "amb__" not in p and not any(x["db"] in p for x in I[:0]), jid
    names = {x["db"] for x in I}
    assert not any(n in p for p in pr.values() for n in names if "__" in n), "a database name is in a prompt"
    json.dump(index, open(CACHE / f"{t}_index.json", "w"))
    n = OL.export(t, pr)
    d = OL.ROOT / t / "bundles"; d.mkdir(parents=True, exist_ok=True)
    have = {j["id"] for p in d.glob("*.in.json") for j in json.load(open(p))["jobs"]}
    todo = collections.defaultdict(list)
    for jid in sorted(pr):
        if jid not in have and not (OL.ROOT / t / f"{jid}.out.json").exists(): todo[jid[:3]].append(jid)
    nb = 0
    for c, js in todo.items():
        for i in range(0, len(js), PER_BUNDLE):
            p = d / f"{c}_b{i // PER_BUNDLE:03d}.in.json"
            json.dump({"jobs": [{"id": k, "prompt": pr[k]} for k in js[i:i + PER_BUNDLE]]}, open(p, "w"), indent=1); nb += 1
    print(f"{t}: {len(I)} questions, {len(pr)} jobs ({n} new), {nb} bundles written, prompt tokens about {sum(len(p) for p in pr.values()) // 4:,}")


def plan(s, model):
    """Pending bundles, about AGENT_TOKENS of prompts per subagent, never two contexts in one subagent."""
    d = OL.ROOT / task(s, model) / "bundles"
    pend = sorted(str(p) for p in d.glob("*.in.json") if not (d / p.name.replace(".in.json", ".out.json")).exists())
    by = collections.defaultdict(list)
    for p in pend: by[p.split("/")[-1][:3]].append(p)
    groups = []
    for c in sorted(by):
        cur, size = [], 0
        for p in by[c]:
            n = os.path.getsize(p) // 4
            if cur and size + n > AGENT_TOKENS:
                groups.append(cur); cur, size = [], 0
            cur.append(p); size += n
        if cur: groups.append(cur)
    print(json.dumps(groups))
    return groups


def answers(s, model):
    """{question id: bool} for answered questions."""
    t = task(s, model); p = CACHE / f"{t}_index.json"
    if not p.exists(): return {}
    index, ans, out = json.load(open(p)), OL.collect(t), {}
    for jid, ids in index.items():
        a = ans.get(jid) or {}
        for i, qid in enumerate(ids):
            v = a.get(str(i + 1))
            if isinstance(v, dict) and "a" in v: out[qid] = bool(v["a"])
    return out


def prf(y, h):
    y, h = np.asarray(y, bool), np.asarray(h, bool); tp = (y & h).sum()
    return dict(F1=200 * tp / max(h.sum() + y.sum(), 1), P=100 * tp / max(h.sum(), 1), R=100 * tp / max(y.sum(), 1), FA=100 * (h & ~y).sum() / max((~y).sum(), 1))


def ours(s, tag):
    """{question id: flag} of our model on the same questions (stored features, fixed rule at 0.5)."""
    import detector as D
    I = items(s)
    if s == "amb440":
        F = pickle.load(open(CACHE / f"ext440_ours_{tag}.pkl", "rb")); return {x["id"]: D.score(F[(x["db"], x["q"])]) >= .5 for x in I}
    if s == "amb3819":                                   # vague: detfeats_<tag>_ambrosia-test; scope and attachment: evalkinds_<tag>_scope_att_test
        F = {(f["db"], f["q"]): f for f in pickle.load(open(CACHE / f"detfeats_{tag}_ambrosia-test.pkl", "rb"))}
        F.update(pickle.load(open(CACHE / f"evalkinds_{tag}_scope_att_test.pkl", "rb")))
        return {x["id"]: D.score(F[(x["db"], x["q"])]) >= .5 for x in I if (x["db"], x["q"]) in F}
    if s == "bird":                                       # as tag_report.py: groups whose probe queries give the same result are cut
        import filter_eval as FE_
        P = json.load(open(CACHE / "group_probes_bird.json"))
        FE_.OUT.update({db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in P.items()})
        Fb = pickle.load(open(CACHE / f"bird_feats_{tag}.pkl", "rb"))
        return {x["id"]: D.score(FE_.cut(Fb[x["db"], x["q"]], x["db"], ("same",))) >= .5 for x in I}
    F = {(f["db"], f["q"]): f for f in pickle.load(open(CACHE / f"detfeats_{tag}_{s}.pkl", "rb"))}
    return {x["id"]: D.score(F[(x["db"], x["q"])]) >= .5 for x in I}


def report():
    rows = []
    for s in SETS:
        I = {x["id"]: x for x in items(s)}
        systems = {}
        for tag in ("EU10", "EL10", "AX10"):
            try: systems[f"ours {tag}"] = ours(s, tag)
            except Exception as e: print(s, tag, "ours not available:", type(e).__name__, e)
        for m in ("opus", "sonnet"):
            a = answers(s, m)
            if a: systems[f"zero-shot {m}"] = a
        p = CACHE / f"full_flags_intentrl_{s}.json"
        if p.exists(): systems["IntentRL-4B"] = {int(k): v for k, v in json.load(open(p)).items()}
        if s == "amb440" and (CACHE / "ext440_flags_intentrl_full.json").exists():      # ext_intentrl.py run, context with rows
            fl = {(d, q): v for d, q, v in json.load(open(CACHE / "ext440_flags_intentrl_full.json"))}
            systems["IntentRL-4B"] = {x["id"]: bool(fl[(x["db"], x["q"])]) for x in I.values() if (x["db"], x["q"]) in fl}
        for m in ("opus", "sonnet", "haiku"):                                          # air_api.py
            p = CACHE / f"full_flags_air_{m}_{s}.json"
            if p.exists(): systems[f"AIR {m}"] = {int(k): v for k, v in json.load(open(p)).items()}
        print(f"== {s}: {len(I)} questions, {sum(x['y'] for x in I.values())} ambiguous")
        for name, H in systems.items():
            ids = [i for i in I if i in H]
            r = prf([I[i]["y"] for i in ids], [H[i] for i in ids])
            print(f"   {name:18s} answered {len(ids):5d}  F1 {r['F1']:5.1f}  P {r['P']:5.1f}  R {r['R']:5.1f}  clear flagged {r['FA']:5.1f}%")
            rows.append(dict(set=s, system=name, n=len(ids), **{k: round(v, 1) for k, v in r.items()}))
            json.dump({str(i): bool(H[i]) for i in ids}, open(CACHE / f"full_flags_{name.replace(' ', '_')}_{s}.json", "w"))
    json.dump(rows, open(CACHE / "full_results.json", "w"), indent=1)


if __name__ == "__main__":
    {"export": export, "plan": plan, "report": report}[sys.argv[1]](*sys.argv[2:])
