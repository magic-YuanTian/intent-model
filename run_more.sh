#!/bin/zsh
# usage: run_more.sh <split> <shard> <n_shards>
cd /home/yuan/research/intent
export OMP_NUM_THREADS=2
/home/yuan/miniconda3/bin/python -u - "$1" "$2" "$3" <<'PY'
import json, sys, os, styled
sp = json.load(open(".cache/splits.json"))
names = [n for n in sp[sys.argv[1]] if os.path.exists(f".cache/catalogue3_{n}.json")]
k, n = int(sys.argv[2]), int(sys.argv[3])
for nm in names[k::n]:
    try:
        styled.more(nm)
    except Exception as e:
        print(nm, "FAILED", type(e).__name__, e)
PY
