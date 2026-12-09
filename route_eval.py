"""Sending part of the questions to a large model: accuracy against the share sent.  (stored answers only, no new LLM call)

The detector decides alone unless a routing rule sends the question to the LLM, whose answer is then used.  Rules:
    band      send when the score is between lo and hi (the detector is unsure)
    words     send when no structure rule fires (each-or-all, all-or-any of the named, condition after "A and B") and a word
              group is in play: the best word group, read without the strength gate, is at least t
Parameters are chosen on one half of the databases (best F1 with at most BUDGET of the questions sent) and measured on
the other half, both ways; the table gives the held-out numbers pooled over the two halves.

    JOINT_TAG=<tag> python route_eval.py [opus|sonnet]
Questions: the 801 AMBROSIA and 300 AmbiQT questions of baseline_llm2.py (separated protocol on AMBROSIA).
"""
import hashlib, itertools, sys
import numpy as np
import ambiguity_score as S, baseline_llm2 as B, curve as C, precise_compare as PC

STRUCT = ("every ", "several named ", "kinds of ", "condition on ")
NAMES = {"amb": "structure", "ambv": "word", "ambiqt": "AmbiQT"}


def rows(model):
    F = PC.test_feats(); V = {(x["db"], x["q"]): x for x in PC.DE.feats("ambrosia-test")}
    Q = {s: {(x["db"], x["q"]): x for x in PC.DE.feats(s)} for s in ("ambiqt-heldout", "ambiqt-tables")}
    get = dict(amb=lambda s, db, q: F.get((db, q)), ambv=lambda s, db, q: V.get((db, q)), ambiqt=lambda s, db, q: Q[s].get((db, q)))
    out = []
    for tag in NAMES:
        A = B.answers(tag, model + ("_sep" if tag != "ambiqt" else ""))
        for s, db, q, y in B.items(tag):
            f, a = get[tag](s, db, q), A.get((s, db, q))
            if f is None or a is None:
                continue
            cs = S.components(f, 0.0)
            st = max([c["p"] for c in cs if c["source"] == "rule" and c["name"].startswith(STRUCT)], default=0.0)
            w = max([g["open"] for g in C.all_groups(f)], default=0.0)
            oth = max([c["p"] for c in cs if c["source"] == "rule" and not c["name"].startswith(STRUCT)], default=0.0)
            rel = max([g["pr"] for g in f["groups"]], default=0.0)          # read head: some word group concerns the question
            out.append(dict(other=oth, rel=rel, tag=tag, y=bool(y), llm=bool(a), score=S.score(f), struct=st, word=w, half=int(hashlib.md5(db.encode()).hexdigest(), 16) % 2))
    return out


def f1(y, h):
    y, h = np.array(y, bool), np.array(h, bool); tp = (y & h).sum(); p = tp / max(h.sum(), 1); r = tp / max(y.sum(), 1)
    return 200 * p * r / max(p + r, 1e-9)


GRID = {"band": [(lo, hi) for lo, hi in itertools.product((.02, .05, .1, .2, .3, .4), (.6, .7, .8, .9, .95, .98))],
        "words": [(t,) for t in (.02, .05, .1, .2, .3, .4, .5, .6, .7, .8)]}
SEND = {"band": lambda r, lo, hi: lo <= r["score"] <= hi, "words": lambda r, t: r["struct"] < .5 and r["word"] >= t}


def apply(R, rule, par):
    send = [SEND[rule](r, *par) for r in R]
    return [r["llm"] if s else r["score"] >= .5 for r, s in zip(R, send)], send


def main(model="opus"):
    R = rows(model); y = [r["y"] for r in R]
    cell = lambda h, send, tag=None: (lambda idx: f"{f1([y[i] for i in idx], [h[i] for i in idx]):5.1f} ({100 * np.mean([send[i] for i in idx]):3.0f}%)")([i for i, r in enumerate(R) if tag in (None, r["tag"])])
    print(f"detector {PC.DE.TAG}, LLM {model}; {len(R)} questions; F1 (share sent to the LLM), held-out")
    print(f"{'rule':34s}" + "".join(f"{NAMES[t] + ' ' + str(sum(r['tag'] == t for r in R)):>16s}" for t in NAMES) + f"{'all':>16s}")
    for name, h, send in (("detector only", [r["score"] >= .5 for r in R], [False] * len(R)), ("LLM only", [r["llm"] for r in R], [True] * len(R))):
        print(f"{name:34s}" + "".join(f"{cell(h, send, t):>16s}" for t in NAMES) + f"{cell(h, send):>16s}")
    # by type, no fitted parameter: structure and calculation types by the detector's rules; the word type by the LLM, which
    # is called only when the read head says that some word group concerns the question (P(not none) >= 0.5)
    for name, gate in (("by type, LLM when a word group concerns it", lambda r: r["rel"] >= .5), ("by type, LLM unless a structure rule fires", lambda r: r["struct"] < .5),
                       ("by type, LLM always for the word type", lambda r: True)):
        send = [bool(gate(r)) for r in R]
        h = [r["struct"] >= .5 or r["other"] >= .5 or (s and r["llm"]) for r, s in zip(R, send)]
        print(f"{name:44s}" + "".join(f"{cell(h, send, t):>16s}" for t in NAMES) + f"{cell(h, send):>16s}")
    for rule in GRID:
        for budget in (.2, .35, .5, 1.0):
            H, SD, chosen = [None] * len(R), [None] * len(R), []
            for half in (0, 1):
                fit = [r for r in R if r["half"] != half]; best = None
                for par in GRID[rule]:
                    h, s = apply(fit, rule, par)
                    if np.mean(s) <= budget:
                        v = f1([r["y"] for r in fit], h); best = max(best or (v, par), (v, par))
                par = best[1] if best else GRID[rule][-1]; chosen.append(par)
                for i, r in enumerate(R):
                    if r["half"] == half:
                        hh, ss = apply([r], rule, par); H[i], SD[i] = hh[0], ss[0]
            print(f"{rule + ', at most ' + str(int(100 * budget)) + '% sent':34s}" + "".join(f"{cell(H, SD, t):>16s}" for t in NAMES) + f"{cell(H, SD):>16s}   chosen {chosen}")


if __name__ == "__main__":
    main(*sys.argv[1:])
