#!/bin/zsh
cd /home/yuan/research/intent
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=3 TOKENIZERS_PARALLELISM=false
for k in 0 1 2 3; do /home/yuan/miniconda3/bin/python -u ambiqt.py build_heldout $k 4 > .cache/heldout_build_$k.log 2>&1 & done
wait
/home/yuan/miniconda3/bin/python -u ambiqt.py eval schema full 0.9 1 modifications_heldout.json 2>&1 | grep -v -i warn > .cache/ambiqt_heldout.log
echo done >> .cache/ambiqt_heldout.log
