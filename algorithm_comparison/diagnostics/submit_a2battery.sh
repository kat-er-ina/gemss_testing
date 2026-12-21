#!/bin/bash
# Plan sec. 50.108: A2's listed build-up on the battery's regression problems (diabetes p 220, preterm p 487; replicates
# 1-10), Mai et al.'s model with the slab tied to the noise or width 1, K 12, 5 starts, every search started from the 5
# largest entries of its random block (the start change checked on the exact problems first). Submits only.
# One job per (dataset, slab, replicate): 40 jobs on cpulong (3 days; the time per fit is unknown at this size, the pilot
# with the old start took 2-25 min per start). Results: ~/amvi_compare/results/a2_battery/A2B_*.{csv,json}
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/algorithm_comparison
R=$BASE/results/a2_battery
L=$BASE/logs/a2_battery
mkdir -p $R $L
git -C $BASE/gemss_testing rev-parse --short HEAD > $R/CODE_COMMIT
IDS=$L/jobids.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; unset PYTHONPATH"
PY="../.venv/bin/python"
ONLY=${1:-}

for ds in preterm diabetes; do
  for sl in noise one; do
    for rep in 1 2 3 4 5 6 7 8 9 10; do
      tag=${ds}_${sl}_r${rep}
      [[ -n "$ONLY" && ! "$tag" =~ $ONLY ]] && continue
      id=$(sbatch -p cpulong -c 1 --mem=8G -t 3-00:00:00 -J "a2b_$tag" -o "$L/A2B_${tag}_%j.out" --parsable --wrap \
        "$HDR; $PY diagnostics/a2_battery.py --dataset $ds --reps $rep --slab $sl --K 12 --start-size 5 --resume --out $R/A2B_$tag.csv") \
        && echo "$id $tag" >> $IDS || echo "FAILED $tag" >> $IDS
    done
  done
done
