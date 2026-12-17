"""Ablation of the word-group score: is the Role head needed?  No LLM, no training: stored features are rescored.
    python ablate_role.py EU10 EB210   -> .cache/ablate_role.json
full       score = min((P(ambiguous) + min(relevance, entropy)) / 2, strength)     the rule until 2026-12-17
read only  score = P(ambiguous)                                                    Read head alone, no Role head, no string evidence, no strength
no role    the released rule: as full, with the Role head's logits set to 0 and relevance = 1 - P(unrelated): Read head + string evidence + strength
read+str.  score = min(P(ambiguous), strength)                                     Read head + strength, no Role head, no string evidence
role only  score = min(min(relevance, entropy), strength)                          the rule before the Read head existed
Rule groups are scored by P(ambiguous) in every variant."""
import json, sys
import numpy as np
import curve as C, full_llm as F, unified as U
from vector_index import CACHE

SETS = ("amb3819", "ambiqt-heldout", "ambiqt-tables", "bird")


def groups(mode):
    def f_(f):
        if mode == "no role": return ALL(f)
        out = []
        for g in f["groups"]:
            s = min(1.0, (g["s1"] + g["s3"]) / 2 / f["top"])
            m = min(U.relevance(g), U.entropy(np.array(g["e"]), np.array(g["xm"]), U.TAU))
            if mode == "read only": out.append(dict(open=g["po"], strength=1.0))
            elif mode == "read+strength": out.append(dict(open=g["po"], strength=s))
            elif mode == "no role":
                h = U.entropy(np.array(g["e"]), np.zeros(len(g["xm"])), U.TAU)
                out.append(dict(open=(g["po"] + min(g["pr"], h)) / 2, strength=s))
            elif mode == "role only": out.append(dict(open=m, strength=s))
            else: out.append(dict(open=(g["po"] + m) / 2, strength=s))
        return out
    return f_


ALL = C.all_groups
res = {}
for tag in sys.argv[1:] or ("EU10", "EB210"):
    for mode in ("full", "no role", "read+strength", "read only", "role only"):
        C.all_groups = groups(mode)
        Y, H, row = [], [], {}
        for s in SETS:
            I = {x["id"]: x["y"] for x in F.items(s)}
            h = F.ours(s, tag); assert len(h) == len(I), (s, len(h), len(I))
            y_, h_ = [I[i] for i in I], [h[i] for i in I]
            row[s] = {k: round(float(v), 1) for k, v in F.prf(y_, h_).items()}
            Y += y_; H += h_
        row["pooled"] = {k: round(float(v), 1) for k, v in F.prf(Y, H).items()}
        res[f"{tag} {mode}"] = row
        print(f"{tag:6s} {mode:13s} " + "  ".join(f"{s}: P {v['P']:5.1f} R {v['R']:5.1f} F1 {v['F1']:5.1f}" for s, v in row.items()), flush=True)
json.dump(res, open(CACHE / "ablate_role.json", "w"), indent=1)
