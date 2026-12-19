#!/bin/bash
# Released checkpoint (EU10) with the rule kinds added after the BIRD coverage check (TRIG_GAPS=1): dev sets and test sets, no training.
cd /home/yuan/research/intent
export PYTHONUTF8=1 LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export JOINT_TAG=EUg JOINT_MODEL=microsoft/deberta-v3-large NO_ROLE=0 TAB_FROM=1 QSUFFIX=0.3 TRIG_GAPS=1
PY=/home/yuan/miniconda3/bin/python
CUDA_VISIBLE_DEVICES=4 $PY -u dev_eval.py score > .cache/var_EUg_dev.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 $PY -u untrained_eval.py > .cache/eval_EUg.log 2>&1
wait; echo EVAL DONE
