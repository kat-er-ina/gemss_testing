#!/bin/bash
# Plan sec. 50.79: the A2 exact test at 20 features (groups of 4), K 2 3 4 6 12, 10 starts; one job per (design, K):
# 2 datasets x seeds 1-10 x 5 K = 100 jobs. Needs ~/amvi_compare/gemss (data). Submits only.
# Results: ~/amvi_compare/results/a2_big/A2_K<K>_<dataset>_s<seed>.csv
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/algorithm_comparison
R=$BASE/results/a2_big
L=$BASE/logs/a2_big
mkdir -p $R $L
git -C $BASE/gemss_testing rev-parse --short HEAD > $R/CODE_COMMIT
IDS=$L/jobids.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; unset PYTHONPATH"
PY="../.venv/bin/python"

sub() {  # sub NAME TIME CMD
  local id
  id=$(sbatch -p cpu -c 1 --mem=6G -t "$2" -J "a2b_$1" -o "$L/$1_%j.out" --parsable --wrap "$3") \
    && echo "$id $1" >> $IDS || echo "FAILED $1" >> $IDS
}

for K in 2 3 4 6 12; do
  [ $K -ge 6 ] && T=20:00:00 || T=10:00:00
  for ds in diabetes preterm; do for s in $(seq 1 10); do
    t=A2_K${K}_${ds}_s$s
    sub $t $T "$HDR; $PY diagnostics/a2_exact.py --dataset $ds --seeds $s --K $K --group-size 4 --n-starts 10 --out $R/$t.csv"
  done; done
done
echo "submitted: $(grep -vc FAILED $IDS)  failed: $(grep -c FAILED $IDS)"
