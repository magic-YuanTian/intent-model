#!/bin/zsh
cd /home/yuan/research/intent
export OMP_NUM_THREADS=2
/home/yuan/miniconda3/bin/python -u - "$1" "$2" <<'PY'
import json, sys, alternatives
from ambiqt import ROOT, DBS
names = [m["name"] for m in json.load(open(ROOT / "modifications.json"))] + DBS
k, n = int(sys.argv[1]), int(sys.argv[2])
for nm in names[k::n]:
    try:
        alternatives.annotate(nm)
    except Exception as e:
        print(nm, "FAILED", type(e).__name__, e)
PY
