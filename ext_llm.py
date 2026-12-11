"""Large-model baselines on the 440 questions of ext_baselines.py, answered by Claude Code subagents (offline-llm skill).

    zs        one call: "is this question ambiguous" (the instruction of baseline_llm.py)
    ambisql   one call: AmbiSQL's detection prompt with its eight examples, taken unchanged from the authors' repository
              (ambisql/prompts/ambiguity_detection_prompt.py, Apache-2.0); flag = non-empty question_set
    air       AIR (arXiv 2610.24248), re-implemented from the paper (no code released): Anchor -> Adversary rounds
              (skipped when the Anchor's confidence >= 0.95; an alternative below 0.5 is dropped; at most 5 interpretations)
              -> one SQL per interpretation (retry on an execution error, 3 attempts) -> interpretations with the same result
              are merged; flag = at least two different results.  System texts are the paper's Appendix A.  The paper's five
              few-shot examples are not published: ours are five examples of AMBROSIA's few-shot split (scope, attachment,
              two vague, one clear) from databases outside the test split.  The Synthesizer only words the clarification
              and is not needed for the flag.

Context for every method: the database dump of the authors' file (CREATE statements and all rows), no database name.
A question and its clear rewrites never share a context: the k-th question of a database goes to context k, one subagent
per context and stage.

    python ext_llm.py export <zs|ambisql|air> <model> [n]     # next stage of the method for the first n questions (default all)
    python ext_llm.py report <model>
"""
import collections, csv, json, random, re, sys
import offline_llm as OL
import ext_baselines as EB
from vector_index import CACHE

PER_JOB = 10
ZS = """You are a careful data analyst. A user who cannot see the schema asks a question about a database.
Decide whether the question is AMBIGUOUS: it has two or more readings that a reasonable user could intend, the readings give
different SQL results on this database, and the wording does not select one of them. The ambiguity can be about which column,
table or relationship is meant; about how the same things combine (for example each one separately or common to all, or what a
modifier attaches to); or about an unstated cut-off for a vague word. A question with one clearly dominant reading is not
ambiguous. Judge every numbered input on its own; the inputs are about different databases.

{inputs}

Return JSON only, one entry per input number: {{"1": {{"a": true or false, "p": probability from 0 to 1 that it is ambiguous}}, ...}}"""

AIR_HEAD = """You act as one agent of a text-to-SQL system. Follow the agent instruction for every numbered input separately; the
inputs are about different databases and are independent.

Agent instruction: {system}

Examples of how questions are interpreted (database, question, its valid interpretations with their SQL):
{shots}

{inputs}

Return JSON only, one entry per input number: {fmt}"""
ANCHOR = ("Identify the single most likely interpretation of the user's query against the database schema. Analyze the question "
          "step-by-step, map terms to schema elements, and commit to one clear interpretation. State your mapping choices — do NOT "
          "discuss alternative interpretations or what you didn't choose.\nOutputs: interpretation: Step-by-step analysis: parse the "
          "question, map each key term to table.column in the schema, identify any ambiguity, state your interpretation. "
          "confidence: Confidence 0.0–1.0 that this is the only reasonable interpretation.")
ADVERSARY = ("Determine if the query has a genuinely different interpretation from the anchor's. A valid alternative interpretation "
             "must be completely supported by the natural language query without hallucination. When several earlier interpretations "
             "are listed, the alternative must differ from all of them.\nOutputs: found_alternative: true if a valid but genuinely "
             "different interpretation exists, false otherwise. alternative_interpretation: Step-by-step analysis for the alternative "
             "interpretation. Write 'NONE' if no alternative exists. alternative_confidence: Confidence 0.0–1.0 that the alternative "
             "is valid. 0.0 if no alternative.")
SQLGEN = ("Generate a SQL query from the interpretation. Translate the interpretation into valid SQLite SQL. Output ONLY raw SQL, no "
          "markdown fences. SELECT only the columns the question asks for.\nOutputs: sql_query: Raw SQL query implementing the interpretation.")
FMT = dict(anchor='{"1": {"interpretation": "...", "confidence": 0.0}, ...}',
           adv='{"1": {"found_alternative": true or false, "alternative_interpretation": "...", "alternative_confidence": 0.0}, ...}',
           sql='{"1": {"sql_query": "..."}, ...}')
T_ANCHOR, T_ADV, K = 0.95, 0.5, 5


def questions(n=None):
    """The 440 questions in a fixed random order, each with its context number (k-th question of its database)."""
    I = EB.items(); order = list(range(len(I))); random.Random(0).shuffle(order); seen = collections.Counter(); out = []
    for i in order:
        x = dict(I[i], id=i, ctx=seen[I[i]["db"]]); seen[x["db"]] += 1; out.append(x)
    return out[:int(n)] if n else out


def shots():
    """Five examples of AMBROSIA's few-shot split whose databases are not in the test split."""
    import ambrosia as A
    csv.field_size_limit(10 ** 9)
    R = list(csv.DictReader(open(EB.SRC, encoding="utf8"))); test = {r["db_file"] for r in R if r["split"] == "test"}
    orig = {(r["db_file"], r["question"]) for r in csv.DictReader(open(A.SRC / "data" / "ambrosia.csv", encoding="utf8")) if r["split"] == "few_shot_examples"}
    key = lambda r: (r["db_file"], re.sub(r" Show them in one table\.$", "", r["question"]))
    pool = [r for r in R if r["db_file"] not in test and key(r) in orig]
    inter = collections.defaultdict(list)
    for r in pool:
        if r["is_ambiguous"] == "False": inter[(r["db_file"], r["ambig_question"])].append(r)
    amb = sorted((r for r in pool if r["is_ambiguous"] == "True" and len(inter[(r["db_file"], r["question"])]) >= 2), key=lambda r: (r["db_file"], r["question"]))
    pick, used = [], set()
    for t in ("scope", "attachment", "vague", "vague"):
        r = next(r for r in amb if r["ambig_type"] == t and r["db_file"] not in used); used.add(r["db_file"])
        pick.append((r, inter[(r["db_file"], r["question"])]))
    c = next(r for r in sorted(pool, key=lambda r: (r["db_file"], r["question"])) if r["is_ambiguous"] == "False" and r["db_file"] not in used)
    pick.append((c, [c]))
    out = []
    for k, (r, ins) in enumerate(pick):
        lines = "\n".join(f"  interpretation {j + 1}: {x['question']}\n    SQL: {' '.join(x['gold_queries'].split())}" for j, x in enumerate(ins))
        out.append(f"Example {k + 1}\nDatabase:\n{r['db_dump_processed'].strip()}\nQuestion: {r['question']}\n{lines}")
    return "\n\n".join(out)


def jobs(task, rows, render, head):
    """rows: [(question dict, payload)].  One job = PER_JOB inputs of one context.  Writes the index for ingest."""
    by = collections.defaultdict(list)
    for x, p in rows: by[x["ctx"]].append((x, p))
    pr, index = {}, {}
    for c in sorted(by):
        for j in range(0, len(by[c]), PER_JOB):
            part = by[c][j:j + PER_JOB]; jid = f"c{c:02d}_{j // PER_JOB:02d}"
            inputs = "\n\n".join(f"### Input {i + 1}\n{render(x, p)}" for i, (x, p) in enumerate(part))
            pr[jid] = head(inputs); index[jid] = [[x["id"], p] for x, p in part]
            assert "amb__" not in pr[jid]
    json.dump(index, open(CACHE / f"{task}_index.json", "w"))
    n = OL.export(task, pr)
    ctxs = collections.defaultdict(list)
    for jid in pr: ctxs[jid[:3]].append(str(OL.ROOT / task / f"{jid}.in.json"))
    print(task, "|", len(rows), "inputs,", len(pr), "jobs,", n, "new | prompt tokens about", sum(len(p) for p in pr.values()) // 4)
    for c, fs in sorted(ctxs.items()):
        print("  context", c, len(fs), "jobs:", " ".join(f for f in fs if f in OL.pending(task)))


def answers(task):
    """{question id: [(payload, answer)]} of a finished stage."""
    p = CACHE / f"{task}_index.json"
    if not p.exists(): return None
    index, ans, out = json.load(open(p)), OL.collect(task), collections.defaultdict(list)
    sk = CACHE / f"{task}_skipped.json"       # jobs a subagent could not answer (stopped by the provider): an Adversary
    skipped = set(json.load(open(sk))) if sk.exists() else set()      # round without an answer adds no interpretation
    for jid, part in index.items():
        a = ans.get(jid) or {}
        for i, (qid, payload) in enumerate(part):
            v = a.get(str(i + 1)) if jid not in skipped else dict(skipped=True)
            if isinstance(v, dict): out[qid].append((payload, v))
    return out


base = lambda x: f"Database:\n{x['dump'].strip()}\nQuestion: {x['q']}"


def export(method, model, n=None):
    Q = questions(n); t = f"ext_{method}_{model}"
    if method == "zs":
        return jobs(t, [(x, None) for x in Q], lambda x, p: base(x), lambda inputs: ZS.format(inputs=inputs))
    if method == "ambisql":
        src = open("data/baselines_ext/repos/AmbiSQL/ambisql/prompts/ambiguity_detection_prompt.py", encoding="utf8").read()
        ns = {}; exec(compile(src.split("QuestionRefine_prompt")[0], "ambisql_prompt", "exec"), {}, ns)      # two string constants
        P, E = ns["AmbiguityDetection_prompt"], ns["AmbiguityDetection_examples"]
        body = P.split("**Input:**")[0].format(examples=E.format())
        head = lambda inputs: (body + "\nBelow are several independent inputs about different databases. Apply the task to each one separately.\n\n" + inputs
                               + "\n\nReturn JSON only, one entry per input number, each entry in the output format above: {\"1\": {\"has_ambiguity\": ..., \"question_set\": [...]}, ...}")
        return jobs(t, [(x, None) for x in Q], lambda x, p: f"Question: {x['q']}\nSchema: {x['dump'].strip()}\nEvidence: ", head)
    S = shots(); head = lambda system, fmt: (lambda inputs: AIR_HEAD.format(system=system, shots=S, inputs=inputs, fmt=fmt))
    st = air_state(model, Q)
    if st["stage"] == "anchor":
        return jobs(f"{t}_anchor", [(x, None) for x in Q], lambda x, p: base(x), head(ANCHOR, FMT["anchor"]))
    if st["stage"].startswith("adv"):
        todo = [(x, st["inter"][x["id"]]) for x in Q if x["id"] in st["open"]]
        ren = lambda x, p: base(x) + "\n" + "\n".join(f"{'anchor_interpretation' if i == 0 else f'earlier alternative {i}'}: {a}" for i, a in enumerate(p))
        return jobs(f"{t}_{st['stage']}", todo, ren, head(ADVERSARY, FMT["adv"]))
    if st["stage"].startswith("sql"):
        ren = lambda x, p: base(x) + f"\ninterpretation: {p['interpretation']}" + (f"\nYour previous SQL failed.\nprevious SQL: {p['sql']}\nerror: {p['error']}" if p.get("error") else "")
        return jobs(f"{t}_{st['stage']}", [(x, p) for x in Q for p in st["need_sql"].get(x["id"], [])], ren, head(SQLGEN, FMT["sql"]))
    print("AIR finished for", len(Q), "questions")


def run(db, sql):
    import sqlite3
    from base_intents import load_database
    con = sqlite3.connect(f"file:{load_database(db).path}?mode=ro", uri=True); con.set_progress_handler(lambda: 1, 5_000_000)
    try:
        con.execute(sql).fetchmany(5); return None
    except Exception as e:
        return repr(e)[:200]
    finally:
        con.close()


def air_state(model, Q):
    """Replays the finished stages: interpretations per question, which questions still need an Adversary round or SQL."""
    t = f"ext_air_{model}"; ids = {x["id"]: x for x in Q}
    A = answers(f"{t}_anchor")
    if A is None or any(i not in A for i in ids): return dict(stage="anchor")
    inter = {i: [str(A[i][0][1].get("interpretation", ""))] for i in ids}
    open_ = {i for i in ids if float(A[i][0][1].get("confidence", 0) or 0) < T_ANCHOR}
    for r in range(1, K):
        if not open_: break
        R = answers(f"{t}_adv{r}")
        if R is None or any(i not in R for i in open_): return dict(stage=f"adv{r}", inter=inter, open=open_)
        nxt = set()
        for i in open_:
            v = R[i][0][1]
            if v.get("found_alternative") is True and float(v.get("alternative_confidence", 0) or 0) >= T_ADV and str(v.get("alternative_interpretation", "NONE")).strip().upper() != "NONE":
                inter[i].append(str(v["alternative_interpretation"])); nxt.add(i)
        open_ = nxt
    sql = {i: [None] * len(inter[i]) for i in ids}; need = {i: [dict(k=k, interpretation=a) for k, a in enumerate(inter[i])] for i in ids}
    for r in range(1, 4):
        R = answers(f"{t}_sql{r}")
        if R is None or any(sum(1 for p, _ in R.get(i, []) if True) < len(need[i]) for i in need if need[i]):
            return dict(stage=f"sql{r}", inter=inter, need_sql={i: v for i, v in need.items() if v})
        nxt = {}
        for i in need:
            for p, v in R.get(i, []):
                s = str(v.get("sql_query", "")).strip(); s = re.sub(r"^```(?:sql)?|```$", "", s).strip(); sql[i][p["k"]] = s
                err = run(ids[i]["db"], s)
                if err: nxt.setdefault(i, []).append(dict(k=p["k"], interpretation=p["interpretation"], sql=s, error=err))
        need = nxt
        if not need: break
    return dict(stage="done", inter=inter, sql=sql)


def report(model, n=None):
    Q = questions(n); I = [x for x in Q]
    out = {}
    A = answers(f"ext_zs_{model}")
    if A: out[f"zero-shot, {model}"] = {(Q_["db"], Q_["q"]): bool(A[Q_["id"]][0][1].get("a")) for Q_ in Q if Q_["id"] in A}
    A = answers(f"ext_ambisql_{model}")
    if A: out[f"AmbiSQL, {model}"] = {(x["db"], x["q"]): bool(A[x["id"]][0][1].get("question_set")) for x in Q if x["id"] in A}
    st = air_state(model, Q)
    if st["stage"] == "done":
        H, nd, ni = {}, [], []
        for x in Q:
            f, d = EB.flag(x["db"], [s for s in st["sql"][x["id"]] if s]); H[(x["db"], x["q"])] = f; nd.append(d); ni.append(len(st["inter"][x["id"]]))
        out[f"AIR, {model}"] = H
        print(f"AIR: interpretations per question {sum(ni) / len(ni):.2f}, different results per question {sum(nd) / len(nd):.2f}")
    else:
        print("AIR stage:", st["stage"])
    for name, H in out.items():
        EB.line(name, I, H)
        json.dump([[d, q, v] for (d, q), v in H.items()], open(CACHE / f"ext440_flags_{name.replace(', ', '_').replace(' ', '')}{'_n' + str(n) if n else ''}.json", "w"))
    import glob, pickle, detector as D
    for p in sorted(glob.glob(str(CACHE / "ext440_ours_*.pkl"))):
        F = pickle.load(open(p, "rb")); EB.line("ours " + p.split("_")[-1][:-4], I, {k: D.score(f) >= .5 for k, f in F.items()})
    for c in ("full", "schema"):
        p = CACHE / f"ext440_flags_intentrl_{c}.json"
        if p.exists(): EB.line(f"IntentRL-4B, {c}", I, {(d, q): bool(v) for d, q, v in json.load(open(p))})


if __name__ == "__main__":
    {"export": export, "report": report}[sys.argv[1]](*sys.argv[2:])
