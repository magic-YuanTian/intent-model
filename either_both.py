"""Exclusive vs joint readings as explicit intents ("either" / "both").

For a vague concept over columns A and B (concepts.py), a question can mean A only, B only, both A
and B, or leave it open which one ("either"). Only the last is ambiguous. Per-column intents with
independent probabilities cannot tell "both" (A and B high) from "either" (A and B split), so here
the four readings are separate intents, each with example questions written offline by an LLM.

Online (no LLM): the question is embedded and matched against all example questions of its
database, plus the database's ordinary catalogue questions as a "none of these" class. The
ambiguity score is the similarity-weighted share of "either" examples among the nearest ones.

    python either_both.py gen          # offline examples for every AMBROSIA database
    python either_both.py eval
"""
from __future__ import annotations

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from base_intents import load_database
from concepts import concepts
from pipeline import schema_text
from vector_index import CACHE, _json, chat, embed

MODEL = "gpt-5.4"

PROMPT = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Each concept below is an everyday word that could refer to two or more columns. For each concept
write short user questions of four kinds:
  "either": uses the vague word, so it stays open WHICH ONE of the columns is meant (4 questions)
  "only":   for each column, questions that clearly ask for that column alone (2 per column)
  "both":   questions that clearly ask for all of the columns together (3 questions)
Make the questions of different kinds as similar to each other as possible (same topic, same
filters), differing only in how the concept is worded, the way a careful annotator would turn a
vague question into precise ones. Vary the topics and filters across questions.

Concepts:
{concepts}

Return JSON only:
{{"concepts": [{{"phrase": "...", "either": ["..."], "only": {{"t.c": ["...", "..."]}}, "both": ["..."]}}]}}"""


PROMPT2 = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Each group below lists schema elements (columns, or whole tables) that one broader everyday word
can stand for, with some of those broader words. For each group write user questions of three kinds:
  "either": uses a broader word (one of the listed phrases or a similar one) and never names a
            member, so it stays open WHICH member is meant                      (6 questions)
  "only":   for each member, questions that clearly ask for that member alone   (3 per member)
  "both":   questions that clearly ask for all the members together             (3 questions)

Write them the way different real users would: some short, some long with filters, ordering,
counting or several requested items; questions as well as commands ("Show me ...", "List ...").
Use values from the samples. Build the kinds as near-copies of each other: take one "either"
question and change only the wording of the notion to get its "only" and "both" versions, the
way a careful annotator turns a vague question into precise ones.

Groups:
{groups}

Return JSON only, one entry per group, in the same order:
{{"groups": [{{"n": <group number>, "either": ["..."], "only": {{"<member>": ["...", "...", "..."]}}, "both": ["..."]}}]}}"""

SOURCE = "groups"          # "groups": groups.py (current); "concepts": concepts.py (first version)


def gen(name: str) -> list[dict]:
    return gen2(name) if SOURCE == "groups" else gen1(name)


def gen2(name: str) -> list[dict]:
    """Example questions for the either / only / both intents of every exclusive group
    (groups.space). Cached per group, so new groups only cost their own LLM call."""
    import groups as G
    path = CACHE / f"eitherboth2_{name}.json"
    done = json.load(open(path)) if path.exists() else []
    key = lambda g: "|".join(sorted(g["members"]))
    have = {key(x): x for x in done}
    gs = G.space(name)
    todo = [g for g in gs if key(g) not in have]
    if todo:
        db = load_database(name)
        schema, fks = schema_text(db)
        for lo in range(0, len(todo), 8):
            part = todo[lo:lo + 8]
            lst = "\n".join(f"{i + 1}. {g['kind']}: {', '.join(g['members'])}   broader words: "
                            f"{', '.join(g['phrases']) or '(choose the everyday words a user would say)'}"
                            for i, g in enumerate(part))
            try:
                raw = _json(chat(PROMPT2.format(db=name, schema=schema, fks=fks, groups=lst), model=MODEL,
                                 max_tokens=14000)).get("groups", [])
            except Exception as e:
                print(name, "failed", type(e).__name__, file=sys.stderr)
                continue
            for x in raw:
                try:
                    g = part[int(x.get("n")) - 1]
                except Exception:
                    continue
                only = {m: [str(q) for q in (x.get("only") or {}).get(m, [])] for m in g["members"]}
                if not all(only.values()):                         # the LLM may key members differently
                    vals = list((x.get("only") or {}).values())
                    if len(vals) == len(g["members"]):
                        only = {m: [str(q) for q in v] for m, v in zip(g["members"], vals)}
                have[key(g)] = {"phrase": " / ".join(g["phrases"]), "kind": g["kind"], "members": g["members"],
                                "either": [str(q) for q in x.get("either", [])], "only": only,
                                "both": [str(q) for q in x.get("both", [])]}
        json.dump(list(have.values()), open(path, "w"), indent=1)
    src = {key(g): g.get("source", "facet") for g in gs}
    return [dict(have[key(g)], source=src[key(g)]) for g in gs if key(g) in have]


def gen1(name: str) -> list[dict]:
    path = CACHE / f"eitherboth_{name}.json"
    if path.exists():
        return json.load(open(path))
    db = load_database(name)
    cs = concepts(db)
    if not cs:
        json.dump([], open(path, "w"))
        return []
    schema, fks = schema_text(db)
    lst = "\n".join(f"- \"{c['phrase']}\": " + ", ".join(c["columns"]) for c in cs)
    try:
        out = _json(chat(PROMPT.format(db=name, schema=schema, fks=fks, concepts=lst), model=MODEL,
                         max_tokens=12000)).get("concepts", [])
    except Exception as e:
        print(name, "failed", type(e).__name__, file=sys.stderr)
        return []
    json.dump(out, open(path, "w"), indent=1)
    return out


def pool(name: str, n_other: int = 300) -> tuple[list[str], list[str]]:
    """(texts, class per text) with classes either / specific / other."""
    texts, cls = [], []
    for c in gen(name):
        for q in c.get("either", []):
            texts.append(str(q)); cls.append("either")
        for qs in (c.get("only") or {}).values():
            for q in qs:
                texts.append(str(q)); cls.append("specific")
        for q in c.get("both", []):
            texts.append(str(q)); cls.append("specific")
    cat = json.load(open(CACHE / f"catalogue3_{name}.json"))
    qs = sorted({c["question"] for c in cat})
    for q in random.Random(0).sample(qs, min(n_other, len(qs))):
        texts.append(q); cls.append("other")
    return texts, cls


def similarities(split: str) -> list[dict]:
    """Per question: cosine similarity to every example question of its database, with each
    example's class (1 = either) and group index. Cached."""
    import pickle
    import ambrosia
    path = CACHE / f"eb2_sims_{split}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    rows = ambrosia.test_rows(split="test" if split == "test" else "few_shot_examples")
    P = {}
    for n in sorted({r["db"] for r in rows}):
        T, C, K = [], [], []
        for k, c in enumerate(gen(n)):
            for q in c.get("either", []):
                T.append(str(q)); C.append(1); K.append(k)
            for qs in (c.get("only") or {}).values():
                for q in qs:
                    T.append(str(q)); C.append(0); K.append(k)
            for q in c.get("both", []):
                T.append(str(q)); C.append(0); K.append(k)
        P[n] = (T, np.array(C), np.array(K))
    allt = sorted({t for T, _, _ in P.values() for t in T} | {r["question"] for r in rows})
    E = embed(allt)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    ix = {t: i for i, t in enumerate(allt)}
    out = [dict(db=r["db"], q=r["question"], label=bool(r["label"]), kind=r["db_config"],
                sim=(E[[ix[t] for t in P[r["db"]][0]]] @ E[ix[r["question"]]]).astype(np.float32),
                cls=P[r["db"]][1], grp=P[r["db"]][2]) for r in rows]
    pickle.dump(out, open(path, "wb"))
    return out


def score(r: dict, lam: float, beta: float = 4.0) -> float:
    """Ambiguity of one question.

    contrast : similarity to the nearest "either" example minus the nearest "only"/"both" example
               (does the wording look like the vague form or like a precise form?)
    entropy  : over the members of the group the question is closest to, with mass moved to a
               member the question names by its own words (amb_score.mention); 0 if all are named
    score    = contrast + lam * entropy
    """
    from amb_score import mention
    s, c, g = r["sim"], r["cls"], r["grp"]
    if len(s) == 0 or c.all() or not c.any():
        return -1.0
    contrast = float(s[c == 1].max() - s[c == 0].max())
    k = int(g[s.argmax()])
    members = gen(r["db"])[k]["members"]
    m = mention(r["q"], members)
    if (m >= 0.5).all():
        h = 0.0
    else:
        p = np.exp(beta * (m - m.max()))
        p /= p.sum()
        h = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(members)))
    return contrast + lam * h


def evaluate():
    """lam and the threshold are chosen on the AMBROSIA few-shot split; the test split is scored once."""
    import eb_xenc as X
    dev, test = similarities("dev"), similarities("test")
    yd, yt = np.array([r["label"] for r in dev]), np.array([r["label"] for r in test])
    grid = {lam: np.array([score(r, lam) for r in dev]) for lam in (0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)}
    for lam, sd in grid.items():
        print(f"  dev  lam={lam:<4}  AUROC {X.auroc(yd, sd):.3f}")
    lam = max(grid, key=lambda l: X.auroc(yd, grid[l]))
    t = X.best_f1_threshold(yd, grid[lam])
    st = np.array([score(r, lam) for r in test])
    res = dict(lam=lam, threshold=t, dev=X.metrics(yd, grid[lam], t), test=X.metrics(yt, st, t),
               test_no_mention=X.metrics(yt, np.array([score(r, 0) for r in test]), X.best_f1_threshold(yd, grid[0])))
    kinds = np.array([r["kind"] for r in test])
    for k in sorted(set(kinds)):
        res[f"test_{k}"] = X.metrics(yt[kinds == k], st[kinds == k], t)
    print(json.dumps(res, indent=1))
    json.dump(res, open(CACHE / "eb2_result.json", "w"), indent=1)
    json.dump([dict(db=r["db"], q=r["q"], label=r["label"], kind=r["kind"], score=float(v)) for r, v in zip(test, st)],
              open(CACHE / "eb2_rows_test.json", "w"))


def group(which: str) -> list[str]:
    """Database names: AMBROSIA test, AMBROSIA few-shot (our dev set), or Spider train (training)."""
    import ambrosia
    if which == "test":
        return sorted({r["db"] for r in ambrosia.test_rows()})
    if which == "fewshot":
        return sorted({r["db"] for r in ambrosia.test_rows(split="few_shot_examples")})
    if which.startswith("ambiqt"):                       # ambiqt-dev | ambiqt-heldout | ambiqt-tables
        from ambiqt import ROOT
        f = {"dev": "modifications.json", "heldout": "modifications_heldout.json", "tables": "modifications_tables.json"}[which.split("-")[1]]
        return [m["name"] for m in json.load(open(ROOT / f))]
    from base_intents import SPIDER
    return sorted({r["db_id"] for r in json.load(open(SPIDER / "train_spider.json"))})


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        names = group(sys.argv[2])
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(gen, names))
        print(len(names), "databases;", sum(len(r) for r in res), "concepts with examples")
    else:
        evaluate()
