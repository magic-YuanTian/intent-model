#!/bin/bash
# Dev comparison: a tag in the group text that says whether the members hold the same data (base encoder, read only).
#   VREL  = RBs recipe (Clear rows for a stated synonym) + tag;  VRELn = RB recipe + tag.  Scored with the identical-column rule on.
cd "$(dirname "$0")"
./run_variant.sh VREL 4 READ_CTX=rel DUP_STATED=1 DUP_RULE=1 > .cache/var_VREL.log 2>&1 &
./run_variant.sh VRELn 5 READ_CTX=rel DUP_RULE=1 > .cache/var_VRELn.log 2>&1
wait; echo QUEUE DONE
