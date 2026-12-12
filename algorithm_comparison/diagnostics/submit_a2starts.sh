#!/bin/bash
# Plan sec. 50.81: how A2 reaches its optimum (six kinds of start, 5 each), 20 features (groups of 4), K 2 3 4;
# one job per (design, K): 2 datasets x seeds 1-10 x 3 K = 60 jobs. Needs ~/amvi_compare/gemss (data). Submits only.
# The 15-feature half runs on the laptop. Results: ~/amvi_compare/results/a2_starts/A2S_g4_K<K>_<dataset>_s<seed>.csv
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/algorithm_comparison
R=$BASE/results/a2_starts
L=$BASE/logs/a2_starts
mkdir -p $R $L
git -C $BASE/gemss_testing rev-parse --short HEAD > $R/CODE_COMMIT
IDS=$L/jobids.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; unset PYTHONPATH"
PY="../.venv/bin/python"

sub() {  # sub NAME TIME CMD
  local id
  id=$(sbatch -p cpu -c 1 --mem=6G -t "$2" -J "a2s_$1" -o "$L/$1_%j.out" --parsable --wrap "$3") \
    && echo "$id $1" >> $IDS || echo "FAILED $1" >> $IDS
}

for K in 2 3 4; do
  for ds in diabetes preterm; do for s in $(seq 1 10); do
    t=A2S_g4_K${K}_${ds}_s$s
    sub $t 24:00:00 "$HDR; $PY diagnostics/a2_exact.py --starts --dataset $ds --seeds $s --K $K --group-size 4 --out $R/$t.csv"
  done; done
done
echo "submitted: $(grep -vc FAILED $IDS)  failed: $(grep -c FAILED $IDS)"
