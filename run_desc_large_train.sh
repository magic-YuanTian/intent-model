#!/bin/bash
# Large models with member descriptions and stated-member Clear rows: training only (test features need the test databases' descriptions).
cd /home/yuan/research/intent
export PYTHONUTF8=1 LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export JOINT_MODEL=microsoft/deberta-v3-large TAB_FROM=1 QSUFFIX=0.3 READ_EXTRA=.cache/trigpairs_aw.json READ_EXTRA_X=1
export JOINT_LR=1e-5 JOINT_BS_ROLE=24 JOINT_BS_READ=16 READ_CTX=desc READ_LEN=192 DUP_STATED=1
PY=/home/yuan/miniconda3/bin/python
JOINT_TAG=RD NO_ROLE=1 CUDA_VISIBLE_DEVICES=4 $PY -u joint.py train 10 > .cache/var_RD.log 2>&1 &
JOINT_TAG=ED NO_ROLE=0 CUDA_VISIBLE_DEVICES=5 $PY -u joint.py train 10 > .cache/var_ED.log 2>&1
wait; echo TRAIN DONE
