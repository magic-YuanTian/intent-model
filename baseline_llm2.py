"""LLM baselines on the two public benchmarks, one task per model (same prompt as baseline_llm.py).

    python baseline_llm2.py export <tag> <model>   # tag "amb": AMBROSIA scope + attachment questions of baseline_llm tag v1
                                                   # tag "ambv": AMBROSIA vague questions of 50 random test databases
                                                   # tag "ambiqt": 150 random questions of AmbiQT held-out and of AmbiQT tables
    python baseline_llm2.py score                  # every model that has answers, and our two checkpoints from cached features

Answers of model "sonnet" on tag "amb" are the ones of baseline_llm.py (task baseline_v1).
Our scores come from cached features (evalkinds_*_scope_att_test.pkl, detfeats_*_ambiqt-*.pkl), so no GPU is used.
"""
import collections, hashlib, json, pickle, random, sys
import numpy as np
import baseline_llm as BL, offline_llm as OL
from vector_index import CACHE

PARTS, BUDGET = 4, 22000              # tokens of prompt per bundle file
N_AMBIQT = 150
OURS = {"10": ("evalkinds_G10_scope_att_test.pkl", "detfeats_G10_{}.pkl"), "11": ("evalkinds_G11s11_scope_att_test.pkl", "detfeats_G11_{}.pkl")}


def items(tag):
    """[(set name, db, question, label)]"""
    if tag == "amb":
        return [(s, db, q, y) for s, db, q, y in BL.items("v1") if s in ("scope", "attachment")]
    if tag == "ambv":                                  # AMBROSIA vague, test split, 50 random databases (as for scope and attachment)
        import ambrosia as A
        rows = A.test_rows(types=("vague",), split="test"); dbs = sorted({r["db"] for r in rows}); random.Random(0).shuffle(dbs)
        return [("vague", r["db"], r["question"], bool(r["label"])) for r in rows if r["db"] in set(dbs[:50])]
    out = []
    for s in ("ambiqt-heldout", "ambiqt-tables"):
        F = pickle.load(open(CACHE / OURS["10"][1].format(s), "rb"))
        rows = sorted({(f["db"], f["q"], bool(f["label"])) for f in F})
        out += [(s, db, q, y) for db, q, y in random.Random(0).sample(rows, N_AMBIQT)]
    return out


def jobs(tag):
    """{job id: (set, db, [questions])}"""
    by = collections.defaultdict(list)
    for s, db, q, _ in items(tag):
        if q not in by[(s, db)]:
            by[(s, db)].append(q)
    out = {}
    for (s, db), qs in by.items():
        h = int(hashlib.md5(db.encode()).hexdigest(), 16)
        for i, q in enumerate(qs):
            k = f"p{(h + i) % PARTS}__{db}" if tag == "amb" else f"p{(h + i) % PARTS}__{s}__{db}"
            out.setdefault(k, (s, db, []))[2].append(q)
    return out


def task(tag, model):
    return "baseline_v1" if (tag, model) == ("amb", "sonnet") else f"baseline2_{tag}_{model}"


def export(tag, model):
    from base_intents import load_database
    from pipeline import schema_text
    t = task(tag, model)
    assert t != "baseline_v1", "already answered"
    sch, pr = {}, {}
    for k, (_, db, qs) in jobs(tag).items():
        if db not in sch:
            sch[db] = schema_text(load_database(db))[0]
        pr[k] = BL.PROMPT.format(db=db, schema=sch[db], qs="\n".join(f"{i + 1}. {q}" for i, q in enumerate(qs)))
    OL.export(t, pr)
    d = OL.ROOT / t / "bundles"; d.mkdir(exist_ok=True)
    files = []
    # model "<name>_sep": one group of bundle files per part, each part for a different annotator, so an
    # ambiguous question and its clear rewrites are never in the same context (the protocol of baseline_llm.py)
    for part in ([f"p{i}__" for i in range(PARTS)] if model.endswith("_sep") else [""]):
        ks = sorted(k for k in pr if k.startswith(part)); random.Random(0).shuffle(ks)
        cur, size = [], 0
        for k in ks:
            if cur and size + len(pr[k]) // 4 > BUDGET:
                files.append((part, cur)); cur, size = [], 0
            cur.append(k); size += len(pr[k]) // 4
        files.append((part, cur))
    for i, (part, c) in enumerate(files):
        f = d / f"{part}b{i:02d}.in.json"
        if not f.exists():
            json.dump({"jobs": [{"id": k, "prompt": pr[k]} for k in c]}, open(f, "w"), indent=1)
        print(f, len(c), "jobs", sum(len(pr[k]) for k in c) // 4, "tokens")
    print(len(pr), "jobs,", sum(len(v[2]) for v in jobs(tag).values()), "questions")


def answers(tag, model):
    t = task(tag, model)
    if not (OL.ROOT / t).exists():
        return {}
    ans, out = OL.collect(t), {}
    for k, (s, db, qs) in jobs(tag).items():
        a = ans.get(k) or {}
        for i, q in enumerate(qs):
            v = a.get(str(i + 1))
            if isinstance(v, dict) and "a" in v:
                out[(s, db, q)] = bool(v["a"])
    return out


def line(name, y, hard):
    y, hard = np.array(y, bool), np.array(hard, bool)
    tp = (y & hard).sum(); p = tp / max(hard.sum(), 1); r = tp / max(y.sum(), 1)
    acc, f1 = 100 * (y == hard).mean(), 100 * 2 * p * r / max(p + r, 1e-9)
    print(f"  {name:24s} n {len(y):4d} acc {acc:5.1f} F1 {f1:5.1f} P{100 * p:3.0f} R{100 * r:3.0f}")
    return acc, f1


def ours(tag, seed):
    import detector as D
    if tag == "amb":
        F = pickle.load(open(CACHE / OURS[seed][0], "rb"))
        return {(s, db, q): D.score(F[(db, q)], True) >= 0.5 for s, db, q, _ in items(tag)}
    out = {}
    for s in ("ambiqt-heldout", "ambiqt-tables"):
        for f in pickle.load(open(CACHE / OURS[seed][1].format(s), "rb")):
            out[(s, f["db"], f["q"])] = D.score(f, True) >= 0.5
    return out


def score():
    for tag in ("amb", "ambiqt"):
        it = items(tag)
        systems = {m: answers(tag, m) for m in ("sonnet", "opus", "opus_sep")}
        systems.update({f"ours seed {s}": ours(tag, s) for s in OURS})
        sets = sorted({s for s, *_ in it})
        for name in sets + ["ALL"]:
            rs = [r for r in it if name == "ALL" or r[0] == name]
            print(f"{tag} / {name}: {len(rs)} questions, {sum(r[3] for r in rs)} ambiguous")
            res = {}
            for m, B in systems.items():
                sub = [r for r in rs if r[:3] in B]
                if sub:
                    res[m] = line(m, [r[3] for r in sub], [B[r[:3]] for r in sub])
            o = [res[k] for k in res if k.startswith("ours")]
            if len(o) == 2:
                print(f"  {'ours, mean of two':24s}        acc {np.mean([a for a, _ in o]):5.1f} F1 {np.mean([f for _, f in o]):5.1f}")


if __name__ == "__main__":
    {"export": lambda: export(*sys.argv[2:4]), "score": score}[sys.argv[1]]()
