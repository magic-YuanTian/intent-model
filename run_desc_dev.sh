#!/bin/bash
# Dev comparison: member descriptions in the group text (base encoder, read only).
cd "$(dirname "$0")"
./run_variant.sh VD 4 READ_CTX=desc READ_LEN=192 > .cache/var_VD.log 2>&1 &
./run_variant.sh VDH 5 READ_CTX=desc+hint READ_LEN=192 > .cache/var_VDH.log 2>&1
wait; echo QUEUE DONE
