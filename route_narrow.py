"""The one judgement sent to a large model: does a word in the question leave open which column or table is meant?

The detector (one small model) does everything else.  For a question it reads every exclusive group of the database.
    rule groups   (decisions that follow from the structure of the database)      -> decided by the detector
    word groups   (several columns or tables that one everyday word can mean)      -> the detector says whether the question
                  touches the group (P(not none) >= TOUCH); for the touched groups the question and the members of the
                  group, nothing else of the schema, go to the LLM, which answers one of
                      one   the wording picks out one member          all   it asks for every member explicitly
                      none  it is not about these members             open  it could mean any of several members
A question is ambiguous when a rule group fires (detector) or the LLM answers "open" for a touched word group.

    JOINT_TAG=<tag> python route_narrow.py export <model>     # task route_narrow_<model>: 10 questions per job
    JOINT_TAG=<tag> python route_narrow.py score <model>
Questions: the 372 AMBROSIA questions of baseline_llm2 tag "ambv" (a question and its rewrites never share a job).
"""
import collections, json, sys
import numpy as np
import ambiguity_score as S, baseline_llm2 as B, offline_llm as OL, precise_compare as PC, triggers as TR
from base_intents import load_database

TOUCH, TOP, PER = 0.5, 4, 10
PROMPT = """A user asks questions about a database. For each question below you see one or more GROUPS of columns or tables
that a single everyday word could refer to. For every group decide how the QUESTION relates to it:

  "one"   the wording of the question picks out one member of the group (by name, by a clear synonym, or by context)
  "all"   the question asks for all members of the group explicitly
  "none"  the question is not about these members
  "open"  the question uses a word that could mean two or more of the members, and nothing in the question says which;
          two reasonable people could write different queries

Judge only what the question says. Do not assume a default reading.

{items}

Answer with one JSON object and nothing else: question number -> group letter -> one of "one", "all", "none", "open".
Example: {{"1": {{"a": "open", "b": "none"}}, "2": {{"a": "one"}}}}"""


def member(D, m):
    if "." not in m:
        return f"table {m} ({', '.join(c.name for c in D.columns.values() if c.table == m)[:120]})"
    c = D.columns.get(m); vs = [str(v)[:25] for v in list(getattr(c, "values", None) or [])[:3]] if c else []
    return f"column {m}" + (f" (e.g. {', '.join(vs)})" if vs else "")


def items():
    """[(key, label, features, [touched group indices])] for the sampled questions that touch a word group."""
    V = {(x["db"], x["q"]): x for x in PC.DE.feats("ambrosia-test")}; out = []
    for s, db, q, y in B.items("ambv"):
        f = V.get((db, q))
        if f is not None:
            idx = sorted((i for i, g in enumerate(f["groups"]) if g["pr"] >= TOUCH), key=lambda i: -f["groups"][i]["pr"])[:TOP]
            out.append(((db, q), bool(y), f, idx))
    return out


def jobs():
    it = [x for x in items() if x[3]]; n = (len(it) + PER - 1) // PER; J = collections.defaultdict(list)
    for i, x in enumerate(sorted(it, key=lambda x: x[0])):          # neighbours (same database) go to different jobs
        J[f"j{i % n:03d}"].append(x)
    out = {}
    for k, xs in J.items():
        txt = []
        for qi, ((db, q), _, f, idx) in enumerate(xs):
            D = load_database(db)
            txt.append(f"{qi + 1}. QUESTION: {q}\n" + "\n".join(f"   group {chr(97 + j)}: " + " | ".join(member(D, m) for m in f["groups"][i]["members"]) for j, i in enumerate(idx)))
        out[k] = (PROMPT.format(items="\n\n".join(txt)), xs)
    return out


def export(model):
    J = jobs(); print(OL.export(f"route_narrow_{model}", {k: p for k, (p, _) in J.items()}), "jobs;", sum(len(x) for _, x in J.values()), "questions,", sum(len(i[3]) for _, x in J.values() for i in x), "groups")


def score(model):
    A = OL.collect(f"route_narrow_{model}"); ans = {}
    for k, (_, xs) in jobs().items():
        a = A.get(k) or {}
        for qi, (key, _, f, idx) in enumerate(xs):
            v = a.get(str(qi + 1))
            if isinstance(v, dict):
                ans[key] = {i: v.get(chr(97 + j)) for j, i in enumerate(idx)}
    It = items(); y = np.array([x[1] for x in It]); sent = np.array([bool(x[3]) for x in It]); got = np.array([x[0] in ans or not x[3] for x in It])
    def f1(h, m=None):
        m = got if m is None else m; yy, hh = y[m], np.array(h)[m]; tp = (yy & hh).sum(); p = tp / max(hh.sum(), 1); r = tp / max(yy.sum(), 1)
        return f"F1 {200 * p * r / max(p + r, 1e-9):5.1f}  P {100 * p:4.1f}  R {100 * r:4.1f}"
    STRUCT = ("every ", "several named ", "kinds of ", "condition on ")
    rule = lambda f, only=None: any(t["open"] >= .5 and (only is None or t["name"].startswith(only)) for t in TR.current(f))
    llm = lambda key, f, need=None: any(v == "open" and (need is None or need(f["groups"][i])) for i, v in ans.get(key, {}).items())
    print(f"detector {PC.DE.TAG}, LLM {model}: {len(It)} questions, {int(y.sum())} ambiguous; a word group is touched in {int(sent.sum())}; answered {int(got.sum())}")
    print(f"   groups sent per question {np.mean([len(x[3]) for x in It]):.2f}")
    print("   detector only                                   ", f1([S.score(f) >= .5 for _, _, f, _ in It]))
    print("   LLM on touched word groups only                 ", f1([llm(k, f) for k, _, f, _ in It]))
    print("   LLM on word groups + detector on all rule groups", f1([llm(k, f) or rule(f) for k, _, f, _ in It]))
    print("   LLM on word groups + detector on structure rules", f1([llm(k, f) or rule(f, STRUCT) for k, _, f, _ in It]))
    print("   LLM only on groups the detector reads as open   ", f1([llm(k, f, lambda g: g["po"] >= .5) or rule(f) for k, _, f, _ in It]),
          f"| groups sent per question {np.mean([sum(f['groups'][i]['po'] >= .5 for i in idx) for _, _, f, idx in It]):.2f}")
    print("   verdicts:", dict(collections.Counter(v for d in ans.values() for v in d.values())))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
