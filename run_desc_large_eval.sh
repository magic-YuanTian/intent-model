#!/bin/bash
# Test features for the large description models, each on its training GPU once its checkpoint exists.
cd /home/yuan/research/intent
export PYTHONUTF8=1 LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export JOINT_MODEL=microsoft/deberta-v3-large TAB_FROM=1 QSUFFIX=0.3 READ_CTX=desc READ_LEN=192
PY=/home/yuan/miniconda3/bin/python
one() {  # tag gpu no_role
  while pgrep -f run_desc_large_train.sh > /dev/null && [ ! -f .cache/joint_${1}10.pt ]; do sleep 30; done
  sleep 60
  [ -f .cache/joint_${1}10.pt ] || { echo "$1 no checkpoint"; return; }
  JOINT_TAG=$1 NO_ROLE=$3 CUDA_VISIBLE_DEVICES=$2 $PY -u untrained_eval.py > .cache/eval_$1.log 2>&1; echo "$1 eval exit $?"
}
one RD 4 1 &
one ED 5 0
wait; echo EVAL DONE
