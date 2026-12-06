#!/bin/zsh
# Rebuild after the database-name fix: offline pipeline for the newly named databases, then dump and baselines.
cd /home/yuan/research/intent
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=3
PY=/home/yuan/miniconda3/bin/python
for i in 0 1 2 3; do $PY ambrosia.py build $i 4 > .cache/log_ambfix_build_$i.txt 2>&1 & done; wait
$PY amb_dump.py ambrosia > .cache/log_ambfix_dump.txt 2>&1
for m in direct interpret sample; do $PY baselines_amb.py $m ambrosia > .cache/log_ambfix_bl_$m.txt 2>&1; done
$PY intentrl_baseline.py ambrosia > .cache/log_ambfix_intentrl.txt 2>&1
echo done > .cache/ambfix_done.txt
