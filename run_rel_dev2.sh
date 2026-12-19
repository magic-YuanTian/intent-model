#!/bin/bash
# Dev comparison, base encoder, read only.  VRELh = VREL + two hard Unrelated rows per duplicate-type row (same table, other column).
# VHN = RBs recipe + Clear rows for rule groups from real questions that have the SQL pattern (trigger_hard.py).
cd "$(dirname "$0")"
./run_variant.sh VRELh 4 READ_CTX=rel DUP_STATED=1 DUP_RULE=1 DUP_HARD=2 > .cache/var_VRELh.log 2>&1 &
./run_variant.sh VHN 5 DUP_STATED=1 READ_EXTRA=.cache/trigpairs_awh.json > .cache/var_VHN.log 2>&1
wait; echo QUEUE DONE
