#!/bin/bash
# Plan sec. 50.87: confirmatory run at 20 features (groups of 4), K 2 3 4, 2 datasets x seeds 1-10.
#   repair  tempering from t 0.1 then repair; starts split over jobs (K 2: all 5; K 3: 3 + 2; K 4: 2 + 2 + 1)   120 jobs
#   brep    build-up then repair, no tempering; all 5 starts in one job                                          60 jobs
# 180 jobs (the normal QOS takes 200 per user). Submits only. The 15-feature half of brep runs on the laptop.
# Results: ~/amvi_compare/results/a2_confirm/A2F_g4_K<K>_<dataset>_s<seed>_<arm>_<starts>.{csv,json}
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/algorithm_comparison
R=$BASE/results/a2_confirm
L=$BASE/logs/a2_confirm
mkdir -p $R $L
git -C $BASE/gemss_testing rev-parse --short HEAD > $R/CODE_COMMIT
IDS=$L/jobids.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; unset PYTHONPATH"
PY="../.venv/bin/python"

sub() {  # sub K DATASET SEED ARM "STARTS"
  local id t=A2F_g4_K$1_$2_s$3_$4_$(echo $5 | tr -d ' ')
  id=$(sbatch -p cpu -c 1 --mem=6G -t 24:00:00 -J "a2c_$t" -o "$L/${t}_%j.out" --parsable --wrap \
    "$HDR; $PY diagnostics/a2_exact.py --fw --arms $4 --which $5 --dataset $2 --seeds $3 --K $1 --group-size 4 --out $R/$t.csv") \
    && echo "$id $t" >> $IDS || echo "FAILED $t" >> $IDS
}

for ds in diabetes preterm; do for s in $(seq 1 10); do
  for K in 2 3 4; do sub $K $ds $s brep "0 1 2 3 4"; done
  sub 2 $ds $s repair "0 1 2 3 4"
  for w in "0 1 2" "3 4"; do sub 3 $ds $s repair "$w"; done
  for w in "0 1" "2 3" "4"; do sub 4 $ds $s repair "$w"; done
done; done
echo "submitted: $(grep -vc FAILED $IDS)  failed: $(grep -c FAILED $IDS)"
