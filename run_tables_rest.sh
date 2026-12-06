#!/bin/zsh
cd /home/yuan/research/intent
export OMP_NUM_THREADS=2
/home/yuan/miniconda3/bin/python -u - "$1" <<'PY'
import sys, styled
from base_intents import load_database
from confusable import cross_groups, schema_groups
nm = sys.argv[1]
styled.full(nm); db = load_database(nm); schema_groups(db); cross_groups(db)
print("built", nm, flush=True)
PY
