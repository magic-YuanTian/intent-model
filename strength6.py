"""Strength of the word groups, judged again offline (pilot on the few-shot databases).

verify3.py and groups.verified put the database name in the prompt.  An AMBROSIA name contains the word that is vague in
that database ("amb__vague_2cols_cost"), so those strengths were judged with a hint.  Here the judge never sees the name.
Two variants, one job per database, every group of the database in the same job:
    plain     the verify3 prompt without the database name
    compare   the judge first picks the few groups a real question would leave open, then rates all groups against them

    python strength6.py export <plain|compare>    # jobs db00.. -> task strength6_<variant>, packed in bundles
    python strength6.py ingest <plain|compare>    # -> .cache/groups_strength6_<variant>.json {db: {group key: {relations, word}}}
    python strength6.py report                    # few-shot word questions: stored strength against each variant (AW10 features)
"""
import json, pickle, sys
import numpy as np

import offline_llm as OL
import verify3 as V3
from vector_index import CACHE

DBS = CACHE / "strength6_dbs.json"
KEYS = V3.KEYS
key = lambda g: "|".join(sorted(g["members"]))

HEAD = """A user asks questions about this database in plain English without seeing the schema.

Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}
"""
PLAIN = HEAD + V3.PROMPT.split("Relationships: {fks}\n", 1)[1]
COMPARE = HEAD + """
Below are ALL candidate groups of schema elements (columns, or whole tables) of this database.  For a group to matter,
a user must be likely to say one everyday word that could mean any ONE of its members, so that the question does not
say which member is wanted.

Work in two steps.
Step 1.  Read all groups and compare them.  Pick the groups where this is most clearly the case.  Most databases have
between zero and three such groups, and it is fine to pick none.  Prefer the smallest group that the word covers: when
one group is another group plus a member that fits the word less well, pick the smaller one.
Step 2.  Rate every group with probabilities for four relations that sum to 1, consistent with step 1 (a picked group
gets most of its probability on the first two relations, a group that was not picked gets most on the last two):
  "duplicates":   the members hold the same information stored twice (possibly formatted differently, or two tables
                  holding the same kind of rows under different names).
  "alternatives": the members hold DIFFERENT information of the same kind about the same thing, some everyday word
                  covers each of them, and a correct answer could be any ONE member alone (salary_range / hourly_rate
                  for "pay"; hiring_company / recruitment_agency for "recruiter"; head_chef / sous_chef tables for "chef").
  "parts":        the members are pieces that together make ONE answer, so a user who uses the broader word expects
                  them all at once (first_name / last_name, street / city / zip, start_date / end_date, month / year).
  "different":    different kinds of thing, a thing and its detail, a key and the column that refers to it, or only a
                  catch-all word ("details", "info", "data") would cover them.
Look at the names AND the sample values.

Groups:
{groups}

Return JSON only:
{{"picked": [<group numbers from step 1>], "groups": [{{"n": <group number>, "word": "<best everyday word>", "duplicates": p, "alternatives": p, "parts": p, "different": p}}]}}"""
PROMPTS = dict(plain=PLAIN, compare=COMPARE)


def dbs():
    if DBS.exists():
        return json.load(open(DBS))
    F = pickle.load(open(CACHE / "detfeats_AW10_ambrosia-dev.pkl", "rb"))
    out = sorted({f["db"] for f in F})
    json.dump(out, open(DBS, "w"))
    return out


def export(variant):
    import groups as G
    from base_intents import load_database
    from pipeline import schema_text
    task, pr = f"strength6_{variant}", {}
    for k, name in enumerate(dbs()):
        gs = G.space(name); schema, fks = schema_text(load_database(name))
        lst = "\n".join(f"{i + 1}. {g['kind']}: {', '.join(g['members'])}" for i, g in enumerate(gs))
        p = PROMPTS[variant].format(db="", schema=schema, fks=fks, groups=lst)
        assert name not in p and "amb__" not in p
        pr[f"db{k:02d}"] = p
    n = OL.export(task, pr)
    print(n, "new jobs of", len(pr), "| prompt tokens about", sum(len(p) for p in pr.values()) // 4)
    for b in OL.bundle(task):
        print(b)


def ingest(variant):
    import groups as G
    ans, out, miss = OL.collect(f"strength6_{variant}"), {}, 0
    for k, name in enumerate(dbs()):
        a = ans.get(f"db{k:02d}")
        if not isinstance(a, dict):
            continue
        gs, out[name] = G.space(name), {}
        for x in a.get("groups", []):
            try:
                p = [max(float(x.get(c, 0)), 0.0) for c in KEYS]; s = sum(p) or 1.0
                out[name][key(gs[int(x["n"]) - 1])] = dict(zip(KEYS, [v / s for v in p]), word=str(x.get("word", "")))
            except Exception:
                pass
        miss += len(gs) - len(out[name])
    json.dump(out, open(CACHE / f"groups_strength6_{variant}.json", "w"), indent=1)
    print(len(out), "databases,", sum(len(v) for v in out.values()), "groups judged,", miss, "missing")


def report():
    """The reading model's stored outputs stay; only the strength of every group changes (and the per-database scale `top`)."""
    import copy, detector as D, emb_match as M, triggers as TR
    F = [f for f in pickle.load(open(CACHE / "detfeats_AW10_ambrosia-dev.pkl", "rb"))]
    y = np.array([bool(f["label"]) for f in F])
    rules = np.array([max([t["open"] for t in TR.current(f)], default=0.0) for f in F])

    def line(name, FF):
        s = np.array([D.score(f) for f in FF]); w = np.array([D.score(f, False) for f in FF])
        n_strong = np.mean([sum(1 for g in f["groups"] if min(1.0, (g["s1"] + g["s3"]) / 2 / f["top"]) >= .5) for f in FF])
        print(f"   {name:34s} all groups {M.prf(y, s >= .5)} | word groups only {M.prf(y, w >= .5)} | AUROC word {M.auroc(y, w):.3f} | strong groups per question {n_strong:.2f}")

    print(f"few-shot word questions {len(F)} ({y.sum()} ambiguous), {len({f['db'] for f in F})} databases; rule groups alone {M.prf(y, rules >= .5)}")
    line("stored strength (judge saw the name)", F)
    for v in PROMPTS:
        p = CACHE / f"groups_strength6_{v}.json"
        if not p.exists():
            continue
        S = json.load(open(p)); FF = []
        for f in F:
            f = copy.deepcopy(f); d = S.get(f["db"], {})
            raw = {k: x["duplicates"] + x["alternatives"] for k, x in d.items()}
            top = sorted(raw.values(), reverse=True)[:3]
            f["top"] = max(float(np.mean(top)), 0.05) if top else 1.0
            for g in f["groups"]:
                g["s1"] = g["s3"] = raw.get(key(g), 0.0)
            FF.append(f)
        line(f"new strength, {v}", FF)


if __name__ == "__main__":
    {"export": export, "ingest": ingest, "report": report}[sys.argv[1]](*sys.argv[2:])
