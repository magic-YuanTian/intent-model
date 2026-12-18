#!/bin/bash
# Dev comparison: member descriptions plus Clear rows for member-specific wording (base encoder, read only).
cd "$(dirname "$0")"
./run_variant.sh VDS 4 READ_CTX=desc READ_LEN=192 DUP_STATED=1 > .cache/var_VDS.log 2>&1 &
./run_variant.sh VDSV 5 READ_CTX=desc READ_LEN=192 DUP_STATED=1 REWRITE_VAR=1 > .cache/var_VDSV.log 2>&1
wait; echo QUEUE DONE
