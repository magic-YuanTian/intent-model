"""Precision / recall / F1 of every system on the complete test sets, plus pooled over all 7,509 questions.
    python pr_table.py   -> .cache/pr_table.json"""
import json, sys
import full_llm as F
from vector_index import CACHE

SETS = ("amb3819", "ambiqt-heldout", "ambiqt-tables", "bird")


def systems(s):
    out = {}
    for m in ("haiku", "sonnet", "opus"):
        a = F.answers(s, m)
        if a: out[f"zero-shot {m}"] = a
    p = CACHE / f"full_flags_intentrl_{s}.json"
    if p.exists(): out["IntentRL-4B"] = {int(k): v for k, v in json.load(open(p)).items()}
    p = CACHE / f"full_flags_air_opus_{s}.json"
    if p.exists(): out["AIR opus"] = {int(k): v for k, v in json.load(open(p)).items()}
    for tag in sys.argv[1:] or ("UB10", "UL10", "EB210", "EU10"):
        try: out[f"ours {tag}"] = F.ours(s, tag)
        except Exception as e: print(s, tag, "missing:", type(e).__name__)
    return out


res, pool = {}, {}
for s in SETS:
    I = {x["id"]: x["y"] for x in F.items(s)}
    for name, H in systems(s).items():
        ids = [i for i in I if i in H]
        r = F.prf([I[i] for i in ids], [H[i] for i in ids])
        res.setdefault(name, {})[s] = dict(n=len(ids), full=len(ids) == len(I), **{k: round(float(v), 1) for k, v in r.items()})
        pool.setdefault(name, ([], [], []))
        pool[name][0].extend(I[i] for i in ids); pool[name][1].extend(H[i] for i in ids); pool[name][2].append(len(ids) == len(I))
for name, (y, h, full) in pool.items():
    if len(full) == len(SETS) and all(full):
        res[name]["pooled"] = {k: round(float(v), 1) for k, v in F.prf(y, h).items()}
json.dump(res, open(CACHE / "pr_table.json", "w"), indent=1)
for name, d in res.items():
    print(f"{name:16s} " + "  ".join(f"{s}: P {v['P']:5.1f} R {v['R']:5.1f} F1 {v['F1']:5.1f}{'' if v.get('full', True) else ' (partial n=%d)' % v['n']}" for s, v in d.items()))
