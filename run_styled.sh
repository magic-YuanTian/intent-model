#!/bin/zsh
# usage: run_styled.sh <shard> <n_shards>  -- builds styled catalogues for the split databases
cd /home/yuan/research/intent
export OMP_NUM_THREADS=2
/home/yuan/miniconda3/bin/python -u - "$1" "$2" <<'PY'
import json, sys, styled
sp = json.load(open(".cache/splits.json"))
names = sp["dev"] + sp["train"]
k, n = int(sys.argv[1]), int(sys.argv[2])
for nm in names[k::n]:
    try:
        styled.build(nm)
    except Exception as e:
        print(nm, "FAILED", type(e).__name__, e)
PY
