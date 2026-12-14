"""AIR stages for one set, answered by Claude Code subagents (no API).  Same prompts and state machine as ext_llm.py / air_api.py.
    python air_sub.py <model> <set> export     # writes the jobs of the next stage, prints pending bundle files
    python air_sub.py <model> <set> report     # flags -> .cache/full_flags_air_<model>_<set>.json when all stages are done
"""
import json, sys
import ext_llm as L, offline_llm as OL
from air_api import questions_for
from vector_index import CACHE

model, s, cmd = sys.argv[1:4]
label = model if s == "amb440" else f"{model}_{s}"
L.questions = questions_for(s); Q = L.questions()
st = L.air_state(label, Q)
print("stage:", st["stage"])
if cmd == "export" and st["stage"] != "done":
    L.export("air", label)
    for d in sorted(OL.ROOT.glob(f"ext_air_{label}_*")):
        if d.is_dir():
            p = OL.pending(d.name)
            if p: print(d.name, len(p), "pending"); print("\n".join(OL.bundle(d.name, 3)))
if cmd == "report" and st["stage"] == "done":
    import ext_baselines as EB
    flags = {str(x["id"]): bool(EB.flag(x["db"], [q for q in st["sql"][x["id"]] if q])[0]) for x in Q}
    json.dump(flags, open(CACHE / f"full_flags_air_{model}_{s}.json", "w"))
    import full_llm as FL
    print(s, FL.prf([x["y"] for x in Q], [flags[str(x["id"])] for x in Q]))
