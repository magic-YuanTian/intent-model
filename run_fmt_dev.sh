#!/bin/bash
# Dev comparison: numbered interpretations in the group text instead of "a | b" (base encoder, read only).
cd "$(dirname "$0")"
./run_variant.sh VF 4 GROUP_FMT=num READ_LEN=160 > .cache/var_VF.log 2>&1
echo QUEUE DONE
