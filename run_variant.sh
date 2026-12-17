#!/bin/bash
# One model variant on the development sets: read task only, base encoder unless JOINT_MODEL is given.
#   ./run_variant.sh <tag> <gpu> [ENV=value ...]      -> .cache/joint_<tag>10.pt, .cache/dev_<tag>10.json, log .cache/var_<tag>.log
set -e
cd "$(dirname "$0")"
export PYTHONUTF8=1 LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export JOINT_TAG=$1 CUDA_VISIBLE_DEVICES=$2 JOINT_MODEL=microsoft/deberta-v3-base NO_ROLE=1 TAB_FROM=1 QSUFFIX=0.3 READ_EXTRA=.cache/trigpairs_aw.json READ_EXTRA_X=1
shift 2; for kv in "$@"; do export "$kv"; done
PY=${PY:-/home/yuan/miniconda3/bin/python}
[ -f .cache/joint_${JOINT_TAG}10.pt ] || $PY -u joint.py train 10
$PY -u dev_eval.py score
echo DONE
