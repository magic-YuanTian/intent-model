"""schema -> SQL template -> NL question -> embedding -> vector DB, then evaluation.

Offline, once per database:
  1. templates   : SQL skeletons mined from Spider TRAIN (databases disjoint from the test ones)
  2. instantiate : an LLM fills each template on the target schema and writes the user question
  3. validate    : every generated SQL must execute on the database
  4. signature   : each SQL is reduced to its base-intent atoms + operators (the intent identity)
  5. embed       : the questions go into the vector index

Online, per user question: one embedding call, cosine against the index, scores pooled per
intent signature, softmax, entropy.

    python pipeline.py build concert_singer pets_1
    python pipeline.py eval  concert_singer pets_1
"""
from __future__ import annotations

import collections
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import sqlglot
from sqlglot import exp

from base_intents import SPIDER, Database, load_database
from coverage import decompose
from vector_index import CACHE, _json, chat, embed

N_TEMPLATES = 200
PER_CALL = 10
PER_TEMPLATE = 3
LLM_MODEL = "gpt-5.4-mini"
TRIVIAL_OPS = {"cmp", "and"}


# ----------------------------------------------------------------------------- templates
def template_of(sql: str) -> str:
    tree = sqlglot.parse_one(sql, read="sqlite")

    def f(n):
        if isinstance(n, exp.Column):
            return exp.var("col")
        if isinstance(n, exp.Table):
            return exp.Table(this=exp.to_identifier("tab"))
        if isinstance(n, exp.Literal):
            return exp.var("val")
        if isinstance(n, exp.Alias):
            return n.this
        return n
    return tree.transform(f).sql(dialect="sqlite")


def mine_templates(n: int = N_TEMPLATES) -> list[str]:
    path = CACHE / "templates.json"
    if path.exists():
        return json.load(open(path))[:n]
    counts = collections.Counter()
    for r in json.load(open(SPIDER / "train_spider.json")):
        try:
            counts[template_of(r["query"])] += 1
        except Exception:
            pass
    ranked = [t for t, _ in counts.most_common()]
    json.dump(ranked, open(path, "w"), indent=1)
    return ranked[:n]


# ----------------------------------------------------------------------------- instantiate
PROMPT = """You are preparing a catalogue of questions that users may ask about a database.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Below are SQL templates. In a template, `tab` is any table, `col` any column, `val` any value.
For each template, write up to {m} DIFFERENT concrete SQLite queries on this database that keep
the template's structure exactly, choosing columns that make sense and values taken from the
samples. For each query also write the question a real user would ask to get it. Vary which
tables and columns you use. Skip a template if it does not fit this database.

Templates:
{templates}

Return JSON only: {{"items": [{{"t": <template number>, "sql": "...", "question": "..."}}]}}"""


def schema_text(db: Database) -> tuple[str, str]:
    lines = []
    for t in db.tables:
        cols = [c for c in db.columns.values() if c.table == t]
        lines.append(f"{t}: " + "; ".join(f"{c.name} ({c.type}) {c.samples[:3]}" for c in cols))
    fks = ", ".join(" = ".join(sorted(fk)) for fk in sorted(db.foreign_keys, key=sorted)[:40])
    return "\n".join(lines), fks or "none"


def signature(sql: str, db: Database) -> tuple[frozenset, frozenset]:
    atoms, ops, _ = decompose(sql, db)
    return frozenset(atoms), frozenset(ops - TRIVIAL_OPS)


def build(name: str) -> list[dict]:
    path = CACHE / f"catalogue_{name}.json"
    if path.exists():
        return json.load(open(path))
    db = load_database(name)
    templates = mine_templates()
    schema, fks = schema_text(db)

    def one(start: int) -> list[dict]:
        chunk = templates[start:start + PER_CALL]
        listing = "\n".join(f"{start + i}. {t}" for i, t in enumerate(chunk))
        try:
            reply = chat(PROMPT.format(db=name, schema=schema, fks=fks, m=PER_TEMPLATE,
                                       templates=listing), model=LLM_MODEL, max_tokens=6000)
            return _json(reply).get("items", [])
        except Exception as e:           # a failed batch only shrinks the catalogue
            print(f"  batch {start} failed: {type(e).__name__}", file=sys.stderr)
            return []

    with ThreadPoolExecutor(8) as pool:
        raw = [x for items in pool.map(one, range(0, len(templates), PER_CALL)) for x in items]
    con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "ignore")
    out, seen, n_bad = [], set(), 0
    for x in raw:
        sql, q = str(x.get("sql", "")).strip(), str(x.get("question", "")).strip()
        if not sql or not q or (sql, q) in seen:
            continue
        seen.add((sql, q))
        try:
            con.execute(sql).fetchmany(1)
            atoms, ops = signature(sql, db)
        except Exception:
            n_bad += 1
            continue
        if atoms:
            out.append({"sql": sql, "question": q, "template": x.get("t"),
                        "atoms": sorted(map(list, atoms)), "ops": sorted(ops)})
    print(f"{name}: generated {len(raw)}, kept {len(out)}, rejected {n_bad} (do not execute or parse)")
    json.dump(out, open(path, "w"), indent=1)
    return out


def sig_of(item: dict) -> tuple[frozenset, frozenset]:
    return frozenset(tuple(a) for a in item["atoms"]), frozenset(item["ops"])


# ----------------------------------------------------------------------------- online
def score(question_vecs: np.ndarray, cat_vecs: np.ndarray, sigs: list, tau: float, top: int = 20):
    """Per question: ranked signatures, their probabilities, entropy."""
    sims = question_vecs @ cat_vecs.T
    results = []
    for s in sims:
        best: dict = {}
        for i, sg in enumerate(sigs):
            if s[i] > best.get(sg, -1):
                best[sg] = float(s[i])
        ranked = sorted(best.items(), key=lambda kv: -kv[1])[:top]
        z = np.array([v for _, v in ranked]) / tau
        p = np.exp(z - z.max())
        p /= p.sum()
        results.append(([k for k, _ in ranked], [v for _, v in ranked], p,
                        float(-(p * np.log(p + 1e-12)).sum())))
    return results


def auroc(scores, labels) -> float:
    """Probability that a positive (label 1) gets a higher score than a negative."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.all() or not y.any():
        return float("nan")
    order = s.argsort()
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                      # average ranks over ties
        m = s == v
        ranks[m] = ranks[m].mean()
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def evaluate(names: list[str], tau: float = 0.02) -> None:
    rows = []
    for name in names:
        db = load_database(name)
        cat = build(name)
        sigs = [sig_of(c) for c in cat]
        C = embed([c["question"] for c in cat])
        gold = [(r["question"], r["query"]) for r in json.load(open(SPIDER / "dev.json"))
                if r["db_id"] == name]
        Q = embed([q for q, _ in gold])
        lib, lib_atoms = set(sigs), {s[0] for s in sigs}
        for (q, sql), (ranked, sims, p, h) in zip(gold, score(Q, C, sigs, tau)):
            g = signature(sql, db)
            rows.append({"db": name, "q": q, "sql": sql, "in_lib": g in lib,
                         "atoms_in_lib": g[0] in lib_atoms,
                         "top1": ranked[0] == g, "top5": g in ranked[:5],
                         "top1_atoms": ranked[0][0] == g[0],
                         "top5_atoms": g[0] in [r[0] for r in ranked[:5]],
                         "H": h, "p1": float(p[0]), "sim1": sims[0],
                         "margin": sims[0] - (sims[1] if len(sims) > 1 else 0)})
        print(f"{name}: catalogue {len(cat)} questions, {len(lib)} distinct intents, {len(gold)} test questions")
    n = len(rows)
    f = lambda k, sub=rows: sum(r[k] for r in sub) / max(len(sub), 1)
    inl = [r for r in rows if r["in_lib"]]
    print(f"\n{n} test questions")
    print(f"gold intent present in the catalogue (strict: atoms+operators): {f('in_lib'):.1%}")
    print(f"gold intent present in the catalogue (atoms only):             {f('atoms_in_lib'):.1%}")
    print(f"retrieval, all questions:      top-1 {f('top1'):.1%}   top-5 {f('top5'):.1%}   "
          f"(atoms only: top-1 {f('top1_atoms'):.1%}, top-5 {f('top5_atoms'):.1%})")
    print(f"retrieval, gold in catalogue:  top-1 {f('top1', inl):.1%}   top-5 {f('top5', inl):.1%}   (n={len(inl)})")
    wrong = [not r["top1"] for r in rows]
    print("\ncan a score tell when top-1 is wrong? (AUROC, 0.5 = no signal)")
    print(f"  entropy H            {auroc([r['H'] for r in rows], wrong):.3f}")
    print(f"  1 - top-1 prob       {auroc([1 - r['p1'] for r in rows], wrong):.3f}")
    print(f"  - top-1 similarity   {auroc([-r['sim1'] for r in rows], wrong):.3f}")
    print(f"  - top1/top2 margin   {auroc([-r['margin'] for r in rows], wrong):.3f}")
    miss = [not r["in_lib"] for r in rows]
    print("can a score tell when the gold intent is missing from the catalogue?")
    print(f"  entropy H            {auroc([r['H'] for r in rows], miss):.3f}")
    print(f"  - top-1 similarity   {auroc([-r['sim1'] for r in rows], miss):.3f}")
    json.dump(rows, open(CACHE / "eval_rows.json", "w"), indent=1)


if __name__ == "__main__":
    cmd, names = sys.argv[1], sys.argv[2:]
    if cmd == "build":
        for nm in names:
            build(nm)
    else:
        evaluate(names)
