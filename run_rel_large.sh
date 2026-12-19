#!/bin/bash
# Large encoder, released recipe (EU) plus the same-data tag and Clear rows for a stated synonym.
#   ELR  = EU + READ_CTX=rel DUP_STATED=1        (GPU 4)
#   ELRh = ELR + DUP_HARD=2                       (GPU 5)
# After training: dev sets and test features, each with the identical-column rule on (tag <T>10) and off (tag <T>10nr).
cd "$(dirname "$0")"
export PYTHONUTF8=1 LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export JOINT_MODEL=microsoft/deberta-v3-large NO_ROLE=0 TAB_FROM=1 QSUFFIX=0.3 READ_EXTRA=.cache/trigpairs_aw.json READ_EXTRA_X=1
export JOINT_LR=1e-5 JOINT_BS_ROLE=24 JOINT_BS_READ=16 READ_CTX=rel DUP_STATED=1
PY=/home/yuan/miniconda3/bin/python
one() {  # tag gpu hard
  export JOINT_TAG=$1 CUDA_VISIBLE_DEVICES=$2 DUP_HARD=$3
  [ -f .cache/joint_${1}10.pt ] || $PY -u joint.py train 10 > .cache/var_$1.log 2>&1
  DUP_RULE=1 $PY -u dev_eval.py score >> .cache/var_$1.log 2>&1
  DUP_RULE=0 DET_TAG=nr $PY -u dev_eval.py score >> .cache/var_$1.log 2>&1
  DUP_RULE=1 $PY -u untrained_eval.py > .cache/eval_$1.log 2>&1
  DUP_RULE=0 DET_TAG=nr $PY -u untrained_eval.py > .cache/eval_$1nr.log 2>&1
  echo "$1 done"
}
( one ELR 4 0 ) &
( one ELRh 5 2 ) &
wait; echo QUEUE DONE
