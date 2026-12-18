#!/bin/bash
# Plan sec. 50.101: the build-up alone with only listed sets scored (lbuild) and its control (xbuild0) on the new problems of
# sec. 50.98 (seeds 11-20) and the three public data sets. Submits only.
#   20 features (groups of 4): one job per dataset, seed and K, both arms (60)
#   15 features: one job per dataset and K, all seeds (6)
#   public sets: one job per set and K (9)
# 75 jobs. Results: ~/amvi_compare/results/a2_listed/A2L_*.{csv,json}
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/algorithm_comparison
R=$BASE/results/a2_listed
L=$BASE/logs/a2_listed
mkdir -p $R $L
git -C $BASE/gemss_testing rev-parse --short HEAD > $R/CODE_COMMIT
IDS=$L/jobids.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; unset PYTHONPATH"
PY="../.venv/bin/python"

sub() {  # sub TAG DATASET "SEEDS" K GROUPSIZE
  local id
  id=$(sbatch -p cpu -c 1 --mem=6G -t 24:00:00 -J "a2l_$1" -o "$L/A2L_$1_%j.out" --parsable --wrap \
    "$HDR; $PY diagnostics/a2_listed.py --dataset $2 --seeds $3 --K $4 --group-size $5 --out $R/A2L_$1.csv") \
    && echo "$id $1" >> $IDS || echo "FAILED $1" >> $IDS
}

for K in 4 3 2; do
  for ds in diabetes preterm; do
    for s in $(seq 11 20); do sub g4_K${K}_${ds}_s${s} $ds $s $K 4; done
    sub g3_K${K}_${ds} $ds "$(seq -s ' ' 11 20)" $K 3
  done
  for ds in uscrime college hitters; do sub pub_K${K}_${ds} $ds 0 $K 1; done
done
echo "submitted: $(grep -vc FAILED $IDS)  failed: $(grep -c FAILED $IDS)"
