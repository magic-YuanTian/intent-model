#!/bin/bash
# Released checkpoint (EU10), dev sets, with the group text cut to 1 word (EUwA) or no word (EUwB): no training.
cd "$(dirname "$0")"
L="JOINT_MODEL=microsoft/deberta-v3-large NO_ROLE=0"
./run_variant.sh EUwA 4 $L WORDS_MAX=1 > .cache/var_EUwA.log 2>&1 &
./run_variant.sh EUwB 5 $L WORDS_MAX=0 > .cache/var_EUwB.log 2>&1
wait; echo QUEUE DONE
