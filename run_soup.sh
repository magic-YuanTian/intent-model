#!/bin/bash
# Weight averages of large checkpoints with the released input format, scored on the dev sets.   ./run_soup.sh <gpu> "<new tag> <tags...>" ...
cd "$(dirname "$0")"
export PYTHONUTF8=1 LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export JOINT_MODEL=microsoft/deberta-v3-large NO_ROLE=0 CUDA_VISIBLE_DEVICES=$1; shift
PY=/home/yuan/miniconda3/bin/python
for spec in "$@"; do
  set -- $spec; tag=$1
  [ -f .cache/joint_${tag}10.pt ] || $PY soup.py $spec >> .cache/soup.log 2>&1
  JOINT_TAG=$tag $PY -u dev_eval.py score >> .cache/soup.log 2>&1
done
echo SOUP DONE >> .cache/soup.log
