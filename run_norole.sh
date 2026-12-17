#!/bin/bash
# Ablation: train with the read task only (no role task), then build the test features.  $1 = tag (RB / RL), $2 = model, rest = extra env for joint.py
set -e
cd /home/yuan/research/intent
export PYTHONUTF8=1 LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export JOINT_TAG=$1 JOINT_MODEL=$2 NO_ROLE=1 TAB_FROM=1 QSUFFIX=0.3 READ_EXTRA=.cache/trigpairs_aw.json READ_EXTRA_X=1
shift 2; for kv in "$@"; do export "$kv"; done
PY=/home/yuan/miniconda3/bin/python
[ -f .cache/joint_${JOINT_TAG}10.pt ] || $PY -u joint.py train 10
$PY -u untrained_eval.py
echo DONE
