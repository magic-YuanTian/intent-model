#!/bin/bash
# Large-encoder runs of the training-data fixes and of the input-context variant, with test features.  Logs: .cache/var_<tag>.log
cd "$(dirname "$0")"
L="JOINT_LR=1e-5 JOINT_BS_ROLE=24 JOINT_BS_READ=16"
M=microsoft/deberta-v3-large
( ./run_norole.sh RV $M CUDA_VISIBLE_DEVICES=4 $L DUP_STATED=1 REWRITE_VAR=1 > .cache/var_RV.log 2>&1
  ./run_norole.sh VSL $M CUDA_VISIBLE_DEVICES=4 $L READ_CTX=sch+hint READ_LEN=192 > .cache/var_VSL.log 2>&1 ) &
./run_norole.sh EV $M CUDA_VISIBLE_DEVICES=5 NO_ROLE=0 $L DUP_STATED=1 REWRITE_VAR=1 > .cache/var_EV.log 2>&1
wait
echo QUEUE DONE
