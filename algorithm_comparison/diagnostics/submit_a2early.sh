#!/bin/bash
# Plan sec. 50.89: early4 (tempering with every temperature before t = 1 stopped at 1e-4 nats per 10 iterations, then
# repair) at 20 features, K 2 3 4, 2 datasets x seeds 1-10, all 5 starts per job: 60 jobs. Submits only.
# Results: ~/amvi_compare/results/a2_early/A2F_g4_K<K>_<dataset>_s<seed>_early4.{csv,json}
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/algorithm_comparison
R=$BASE/results/a2_early
L=$BASE/logs/a2_early
mkdir -p $R $L
git -C $BASE/gemss_testing rev-parse --short HEAD > $R/CODE_COMMIT
IDS=$L/jobids.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; unset PYTHONPATH"
for K in 4 3 2; do for ds in diabetes preterm; do for s in $(seq 1 10); do
  t=A2F_g4_K${K}_${ds}_s${s}_early4
  id=$(sbatch -p cpu -c 1 --mem=6G -t 24:00:00 -J "a2e_$t" -o "$L/${t}_%j.out" --parsable --wrap \
    "$HDR; ../.venv/bin/python diagnostics/a2_exact.py --fw --arms early4 --dataset $ds --seeds $s --K $K --group-size 4 --out $R/$t.csv") \
    && echo "$id $t" >> $IDS || echo "FAILED $t" >> $IDS
done; done; done
echo "submitted: $(grep -vc FAILED $IDS)  failed: $(grep -c FAILED $IDS)"
