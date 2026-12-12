"""One table for the external comparison on the literature split (ext_baselines.py).   python ext_table.py [n]

Rows: ours; ours + an LLM by type (a rule group left open -> flag; else, if the read head says a word group concerns
the question, P(not none) >= 0.5, the question goes to the model's zero-shot answer; else clear); every external baseline
with stored flags.  Only questions answered by a system are scored for it (n is printed).
"""
import json, pickle, sys
import numpy as np
import ambiguity_score as S, detector as D, ext_baselines as EB, ext_llm as L
from route_eval import STRUCT
from vector_index import CACHE

TOK = {"zero-shot, opus": 261, "zero-shot, sonnet": 257, "zero-shot, haiku": 275, "AmbiSQL, opus": 344,
       "AIR, opus": 1750, "AIR, sonnet": 1310, "AIR, haiku": 1390}       # measured subagent tokens (thousands) on the 100 questions
ENC = {"EM10": "all-MiniLM-L6-v2, 23M", "EB10": "bge-large-en-v1.5, 335M", "EL10": "DeBERTa-v3-large, 435M"}
NAME = {"opus": "Claude Opus 5.5", "sonnet": "Claude Sonnet 5.5", "haiku": "Claude Haiku 5.5"}


def flags(stem):
    p = CACHE / f"ext440_flags_{stem}.json"
    return {(d, q): bool(v) for d, q, v in json.load(open(p))} if p.exists() else None


def main(n=None):
    n = int(n) if n else None
    I = L.questions(n); suf = f"_n{n}" if n else ""
    rows = []
    for tag, label in (("AW10", "before"), ("AX10", "after: format-suffix training"), ("AX10opus_ns", "after: format-suffix training + word groups by Claude Opus 5.5"),
                       ("EM10", "after, smaller encoder"), ("EB10", "after, other encoder"), ("EL10", "after, larger encoder")):
        enc = ENC.get(tag, "DeBERTa-v3-base, 184M")
        p = CACHE / f"ext440_ours_{tag}.pkl"
        if not p.exists(): continue
        F = pickle.load(open(p, "rb"))
        rows.append((f"Ours, {label}", enc, {k: D.score(f) >= .5 for k, f in F.items()}, 0.0, 0))
        for m in NAME:
            Z = flags(f"zero-shot_{m}{suf}")
            if not Z or tag in ("AW10", "EM10", "EB10") and m != "opus" or tag in ("EM10", "EB10"): continue
            H, sent = {}, []
            for x in I:
                k = (x["db"], x["q"]); f = F.get(k)
                if f is None or k not in Z: continue
                cs = S.components(f, 0.0)
                rule = max([c["p"] for c in cs if c["source"] == "rule"], default=0.0) >= .5
                rel = max([g["pr"] for g in f["groups"]], default=0.0) >= .5
                H[k] = rule or (rel and Z[k]); sent.append(rel and not rule)
            rows.append((f"Ours + LLM by type, {label}", enc.split(",")[0] + " + " + NAME[m], H, float(np.mean(sent)), TOK[f"zero-shot, {m}"] * float(np.mean(sent))))
    for meth, stem in (("Zero-shot prompt", "zero-shot"), ("AmbiSQL", "AmbiSQL"), ("AIR", "AIR")):
        for m in NAME:
            H = flags(f"{stem}_{m}{suf}")
            if H: rows.append((meth, NAME[m], H, 1.0, TOK[f"{stem}, {m}"]))
    for c, label in (("full", "schema + rows"), ("schema", "schema only")):
        H = flags(f"intentrl_{c}")
        if H: rows.append((f"IntentRL-4B ({label})", "Qwen3-4B, fine-tuned", H, None, None))
    print(f"| Method | Model | n | F1 | P | R | False alarms | Each or shared | What a condition covers | One word, several columns | Sent to LLM | Tokens / question |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, model, H, share, tok in rows:
        J = [x for x in I if (x["db"], x["q"]) in H]; y = np.array([bool(x["y"]) for x in J]); h = np.array([H[(x["db"], x["q"])] for x in J])
        def f1(t=None):
            m = np.array([t in (None, x["type"]) for x in J]); tp = (y & h & m).sum()
            return 200 * tp / max(2 * tp + (h & ~y & m).sum() + (y & ~h & m).sum(), 1)
        tp = (y & h).sum()
        print(f"| {name} | {model} | {len(J)} | {f1():.1f} | {100 * tp / max(h.sum(), 1):.1f} | {100 * tp / max(y.sum(), 1):.1f} | {100 * (h & ~y).sum() / max((~y).sum(), 1):.1f}% | "
              f"{f1('scope'):.1f} | {f1('attachment'):.1f} | {f1('vague'):.1f} | {'local model' if share is None else f'{100 * share:.0f}%'} | "
              f"{'0 (local)' if tok is None else f'{tok * 1000 / 100:,.0f}'} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
