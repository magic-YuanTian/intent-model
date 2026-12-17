"""One ambiguity scorer for every database and benchmark.

Offline, per database (LLM only here):
  intent space      base intents and their catalogue                       (base_intents.py, styled.py)
  exclusive groups  schema elements one word can stand for                 (groups.space)
  strength          how far the members are real alternatives, 0..1: mean of two LLM judges
                    (groups.verified, verify3.judged: P(duplicates) + P(alternatives))
  either examples   questions that use the broader word of a group         (either_both.gen2)

Online, per question (small models and lookups, no LLM). For every exclusive group g:
  relevance  r_g   tier "base":   sqrt(min(1, sum over members of P(question uses the member)))
                   tier "+rel":   mean of that and the group relevance model (group_rel.py, trained
                                  once on Spider-train databases, reused on every database)
                   tier "+either": times exp(mu * (s_g - 0.5)), s_g = cosine similarity of the
                                  question to the nearest "either" example of g
  evidence   e_m = the question names member m: by a word of its own name, or by quoting a stored
                   value only m holds (evidence.py); plus the cross-encoder logit x_m (soft)
  entropy    H_g = entropy of q_m ~ exp(BETA * e_m + tau * x_m), normalised by log(#members);
                   several named members count as one reading; all named ("both") -> 0
  score      = max over groups of  r_g * strength_g^alpha * H_g
                   tier "+norm":  strength_g is first divided by the mean of the database's three
                                  largest strengths (capped at 1), so that each database's most
                                  open groups are on the same scale whatever the judges' level was

Members merged into another column by a declared foreign key are mapped to that column first, and
groups whose members collapse to one column are dropped.

DECISION (main result, no threshold fitted): a question is ambiguous iff some group is
    strong  >= 0.5  strength after the per-database normalisation     "the group is a real open choice"
    open    >= 0.5  mean of (a) the reading model P(open | question, group) and
                    (b) min(relevance, entropy) from the evidence above  "the question leaves it open"
The reading model (group_read.py) is trained once, offline, on Spider-train databases only: real
questions labelled by their SQL (none / names a member), minimal LLM rewrites of them into the vague
form on strong groups (real_collect.py, real_rewrite.py), and duplicate-type pairs from the AmbiQT
train split. It is reused unchanged on every database.
"""
from __future__ import annotations

import itertools
import os
from pathlib import Path
import json
import pickle

import numpy as np

import amb_score as A
import evidence as EV
import groups as G
from base_intents import load_database
from eb_xenc import auroc, metrics
from vector_index import CACHE

SPLITS = {
    "ambiqt-dev": lambda: A.load_split("dev"),
    "ambrosia-dev": lambda: A.other_rows("ambrosiadev"),
    "ambiqt-heldout": lambda: A.load_split("heldout"),
    "ambiqt-tables": lambda: A.other_rows("tables"),
    "ambrosia-test": lambda: A.other_rows("ambrosia"),
}
DEV = ("ambiqt-dev", "ambrosia-dev")
BETA = 4.0
TAU = 0.3
TIERS = ("base", "+rel", "+either", "+norm")
key = lambda members: "|".join(sorted(members))


def member_atoms(members: list[str], atoms: list[tuple]) -> list[int]:
    """Indices of the base intents that involve a member (a column, or any column of a member table)."""
    ms = set(members)
    return [i for i, a in enumerate(atoms) if a[0] != "join" and
            any(isinstance(x, str) and (x in ms or x.split(".")[0] in ms) for x in a[1:])]


def _embed(texts: list[str]) -> np.ndarray:
    """Unit-norm embeddings with a small cache of their own."""
    from concurrent.futures import ThreadPoolExecutor
    from vector_index import E
    path = CACHE / "probe_emb.pkl"
    store = pickle.load(open(path, "rb")) if path.exists() else {}
    todo = [t for t in dict.fromkeys(texts) if t not in store]
    if todo:
        raise RuntimeError("LLM gateway is disabled in this project (403 since 2026-11-25); do not call it")
        client = E.make_openai_client(E.OPENAI_API_BASE, E.OPENAI_API_KEY, E.OPENAI_API_VERSION)
        chunks = [todo[i:i + 256] for i in range(0, len(todo), 256)]
        one = lambda ch: [np.asarray(d.embedding, dtype=np.float32)
                          for d in client.embeddings.create(input=ch, model=E.MODEL_NAME).data]
        with ThreadPoolExecutor(8) as ex:
            for ch, vs in zip(chunks, ex.map(one, chunks)):
                store.update(zip(ch, vs))
        pickle.dump(store, open(path, "wb"))
    M = np.stack([store[t] for t in texts])
    return M / np.linalg.norm(M, axis=1, keepdims=True)


def either_similarity(rows: list[dict]) -> list[dict]:
    """Per question: {group key: cosine similarity to the nearest "either" example of that group}."""
    def cached(n):                                    # examples already written offline; never generates
        p = CACHE / f"eitherboth2_{n}.json"
        return json.load(open(p)) if p.exists() else []
    ex = {n: {key(c["members"]): [str(q) for q in c.get("either", []) if str(q).strip()] for c in cached(n)}
          for n in sorted({r["db"] for r in rows})}
    texts = sorted({q for d in ex.values() for qs in d.values() for q in qs} | {r["q"] for r in rows})
    try:
        M = _embed(texts)
    except RuntimeError:                              # new questions: no embedding API; 'es' is unused by decide()
        return [{} for _ in rows]
    ix = {t: i for i, t in enumerate(texts)}
    return [{k: float((M[[ix[q] for q in qs]] @ M[ix[r["q"]]]).max()) for k, qs in ex[r["db"]].items() if qs}
            for r in rows]


def features(split: str) -> list[dict]:
    """Per question, per group: member evidence (name, val), intent probabilities and cross-encoder
    logits of the members (pm, xm), strengths (s1, rel), group relevance model score (rx), similarity
    to the group's either examples (es)."""
    import group_rel as GR
    import verify3 as V3
    from canon import column_classes
    path = CACHE / f"unified4_feats_{split}{os.environ.get('FEAT_TAG', '')}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    rows = SPLITS[split]()
    out, dbs, grp, cls, v1 = [], {}, {}, {}, {}
    for r in rows:
        n = r["db"]
        if n not in dbs:
            dbs[n] = load_database(n)
            grp[n] = V3.judged(n)
            cls[n] = column_classes(dbs[n])
            v1[n] = {key(g["members"]): g["strength"] for g in G.verified(n)}
        P, X = r["P"][0], r["X"][0]
        gs = []
        for g in grp[n]:
            cm = [cls[n].get(m, m) for m in g["members"]]            # FK-merged columns -> their class
            if len(set(cm)) < len(cm):
                continue
            per = [member_atoms([m], r["atoms"]) for m in cm]
            name = A.mention(r["q"], g["members"])
            val = EV.value_evidence(r["q"], g["members"], dbs[n]) if g["kind"] == "columns" else np.zeros(len(per))
            gs.append(dict(members=g["members"], text=GR.group_text(g), s1=v1[n].get(key(g["members"]), 0.5),
                           s3=g["rel"]["duplicates"] + g["rel"]["alternatives"], e=np.maximum(name, val).tolist(),
                           pm=[float(P[i].max()) if i else 0.0 for i in per],
                           xm=[float(X[i].max()) if i else -20.0 for i in per]))
        out.append(dict(db=n, q=r["q"], label=bool(r["label"]), kind=r.get("kind", ""), groups=gs))
    saved = CACHE / "group_rel_scores.pkl"
    R = pickle.load(open(saved, "rb")) if saved.exists() else {}
    miss = sorted({(f["db"], f["q"], key(g["members"]), g["text"]) for f in out for g in f["groups"]
                   if (f["db"], f["q"], key(g["members"])) not in R})
    if miss:
        for m, x in zip(miss, GR.score_pairs([(m[1], m[3]) for m in miss])):
            R[m[:3]] = float(x)
        pickle.dump(R, open(saved, "wb"))
    for f, es in zip(out, either_similarity(out)):
        for g in f["groups"]:
            k = key(g["members"])
            g["rx"] = float(1 / (1 + np.exp(-R[(f["db"], f["q"], k)])))
            g["es"] = es.get(k, 0.5)
    pickle.dump(out, open(path, "wb"))
    return out


def entropy(e: np.ndarray, x: np.ndarray, tau: float) -> float:
    named = e >= 0.5
    if named.all():
        return 0.0
    z = BETA * e + tau * x
    if named.sum() >= 2:                                  # several named members are one reading
        z = np.concatenate([[z[named].max()], z[~named]])
    q = np.exp(z - z.max())
    q /= q.sum()
    return float(-(q * np.log(q + 1e-12)).sum() / np.log(len(e)))


def group_scores(f: dict, tau: float, alpha: float, mu: float = 0.0, tier: str = "+either") -> list[float]:
    out = []
    for g in f["groups"]:
        r = float(np.sqrt(min(sum(g["pm"]), 1.0)))
        if tier != "base":
            r = (r + g["rx"]) / 2
        if tier in ("+either", "+norm"):
            r *= float(np.exp(mu * (g["es"] - 0.5)))
        s = (g["s1"] + g["s3"]) / 2
        if tier == "+norm":
            s = min(1.0, s / f["top"])
        out.append(r * s ** alpha * entropy(np.array(g["e"]), np.array(g["xm"]), tau))
    return out


def score(f: dict, tau: float, alpha: float, mu: float = 0.0, tier: str = "+either") -> float:
    return max(group_scores(f, tau, alpha, mu, tier), default=0.0)


def add_database_scale(rows: list[dict]) -> None:
    """f["top"]: mean of the three largest group strengths of the question's database."""
    top = {}
    for f in rows:
        if f["db"] not in top:
            v = sorted(((g["s1"] + g["s3"]) / 2 for g in f["groups"]), reverse=True)
            top[f["db"]] = max(float(np.mean(v[:3])), 0.05) if v else 1.0
        f["top"] = top[f["db"]]


READ_SEEDS = (10, 11, 12)


def add_reading(rows: list[dict]) -> None:
    """g["po"]: P(the question leaves the group open) from the reading model (group_read.py, trained
    offline on real Spider-train questions; mean over READ_SEEDS)."""
    if not hasattr(add_reading, "R"):
        add_reading.R = [pickle.load(open(CACHE / f"group_read_scores_{k}.pkl", "rb")) for k in READ_SEEDS]
    miss = sorted({(f["db"], f["q"], key(g["members"]), g["text"]) for f in rows for g in f["groups"]
                   if (f["db"], f["q"], key(g["members"])) not in add_reading.R[0]})
    if miss:                                           # new groups: score once with each seed's model
        import group_read as RD
        for k, R in zip(READ_SEEDS, add_reading.R):
            for m, p in zip(miss, RD.score_pairs([(m[1], m[3]) for m in miss], k)):
                R[m[:3]] = p
            pickle.dump(R, open(CACHE / f"group_read_scores_{k}.pkl", "wb"))
    for f in rows:
        for g in f["groups"]:
            k = (f["db"], f["q"], key(g["members"]))
            g["po"] = float(np.mean([R[k][2] for R in add_reading.R]))
            g["pr"] = float(np.mean([1 - R[k][0] for R in add_reading.R]))       # P(the question is about the group)


def relevance(g: dict) -> float:
    """Is the question about this group?  Mean of the cross-encoder's probability that some member is
    used (sqrt of the capped sum over members) and the reading model's 1 - P(none) (g["pr"]).
    History: the first term used API-embedding intent probabilities until 2026-11-27; the second term
    was a separate group-relevance model (group_rel.py, g["rx"]) until the same day - the reading model's
    own "none" class does the same job (mean single-model F1 over six sets 71.1 vs 71.0)."""
    px = 1 / (1 + np.exp(-np.array(g["xm"], dtype=float)))
    px = float(np.sqrt(min(px.sum(), 1.0)))
    return (px + g["pr"]) / 2 if "pr" in g else px


def word_open(g: dict) -> float:
    """P(ambiguous) of a word group, checked against the wording: mean of the read head's P(ambiguous) (g["po"]) and
    min(1 - P(unrelated), entropy of the string evidence over the members). The second term is 0 when the question
    names every member or one member only. No role head (ablate_role.py: 80.9 vs 81.9 pooled F1 with it, large)."""
    return (g["po"] + min(g["pr"], entropy(np.array(g["e"]), np.zeros(len(g["e"])), TAU))) / 2


def decide(f: dict, reader: bool = True) -> list[dict]:
    """The groups that make the question ambiguous (empty list = not ambiguous). Needs f["top"] and,
    with reader=True, g["po"]. reader=False is the earlier rule without the reading model."""
    out = []
    for g in f["groups"]:
        s = min(1.0, (g["s1"] + g["s3"]) / 2 / f["top"])
        r, h = (None, None) if reader else (relevance(g), entropy(np.array(g["e"]), np.array(g["xm"]), TAU))
        o = word_open(g) if reader else min(r, h)
        if o >= 0.5 and s >= 0.5:
            out.append(dict(members=g["members"], open=o, strength=s, relevance=r, entropy=h))
    return out


def macro_f1_threshold(Y: dict, S: dict) -> float:
    cand = np.unique(np.concatenate([S[s] for s in DEV]))
    return max((np.mean([metrics(Y[s], S[s], t)["f1"] for s in DEV]), float(t))
               for t in cand[::max(1, len(cand) // 500)])[1]


def main():
    F = {s: features(s) for s in SPLITS}
    Y = {s: np.array([f["label"] for f in F[s]]) for s in SPLITS}
    for s in SPLITS:
        add_database_scale(F[s])
    res = {}
    for name, reader, text in (("rule", True, "ambiguous iff a group is strong (>= 0.5) and left open (>= 0.5): mean of the reading "
                                              "model and min(relevance, entropy). No threshold fitted"),
                               ("rule-no-reader", False, "same without the reading model")):
        if reader:
            for s in SPLITS:
                add_reading(F[s])
        res[name] = {}
        print(f"[{name}] {text}")
        for s in SPLITS:
            p = np.array([bool(decide(f, reader)) for f in F[s]])
            tp = (p & Y[s]).sum()
            res[name][s] = dict(acc=float((p == Y[s]).mean()), prec=float(tp / max(p.sum(), 1)), rec=float(tp / Y[s].sum()),
                                f1=float(2 * tp / max(p.sum() + Y[s].sum(), 1)))
            print(f"  {s:15s} n={len(Y[s]):5d}  " + "  ".join(f"{k} {v:.3f}" for k, v in res[name][s].items()))
            if s == "ambrosia-test":                   # our own split of its databases (ambrosia_split.json)
                build = set(json.load(open(Path(__file__).parent / "ambrosia_split.json"))["build"])
                for half in ("build", "final"):
                    m = np.array([(f["db"] in build) == (half == "build") for f in F[s]])
                    tp = (p & Y[s] & m).sum()
                    res[name][f"ambrosia-{half}"] = dict(acc=float((p == Y[s])[m].mean()), prec=float(tp / max((p & m).sum(), 1)),
                                                         rec=float(tp / (Y[s] & m).sum()), f1=float(2 * tp / max((p & m).sum() + (Y[s] & m).sum(), 1)))
                    print(f"    {half:13s} n={m.sum():5d}  " + "  ".join(f"{k} {v:.3f}" for k, v in res[name][f"ambrosia-{half}"].items()))
    for tier in TIERS:
        mus = (2.0, 4.0, 8.0) if tier in ("+either", "+norm") else (0.0,)
        grid = {k: {s: np.array([score(f, *k, tier) for f in F[s]]) for s in DEV}
                for k in itertools.product((0, 0.3, 0.6), (0.5, 1, 2), mus)}
        tau, alpha, mu = max(grid, key=lambda k: np.mean([auroc(Y[s], grid[k][s]) for s in DEV]))
        S = {s: np.array([score(f, tau, alpha, mu, tier) for f in F[s]]) for s in SPLITS}
        t = macro_f1_threshold(Y, S)
        print(f"\n[{tier}] selected on dev: tau={tau} alpha={alpha} mu={mu}; one threshold: {t:.3f}")
        res[tier] = {"tau": tau, "alpha": alpha, "mu": mu, "threshold": t}
        for s in SPLITS:
            res[tier][s] = metrics(Y[s], S[s], t)
            kinds = np.array([f["kind"] for f in F[s]])
            line = f"  {s:15s} n={len(Y[s]):5d}  " + "  ".join(f"{k} {v:.3f}" for k, v in res[tier][s].items())
            for k in sorted(set(kinds)):
                m = kinds == k
                if len(set(kinds)) > 1:
                    line += f" | {k}: " + (f"acc {((S[s][m] >= t) == Y[s][m]).mean():.3f}" if Y[s][m].any() else f"flagged {(S[s][m] >= t).mean():.3f}")
            print(line)
            if tier == TIERS[-1]:
                json.dump([dict(db=f["db"], q=f["q"], label=f["label"], kind=f["kind"], score=float(v)) for f, v in zip(F[s], S[s])],
                          open(CACHE / f"unified_rows_{s}.json", "w"))
    json.dump(res, open(CACHE / "unified_result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
