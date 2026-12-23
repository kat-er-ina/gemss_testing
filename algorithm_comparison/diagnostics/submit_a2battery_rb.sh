#!/bin/bash
# Plan sec. 50.124 / 50.129: the battery with the adopted fit (listed fit at cap 200 + Adam phase, sec. 50.123) and the
# stratified readout with AMIS draws (4,000; sec. 50.128), diabetes p 220 / preterm p 487, Mai et al.'s model with the slab
# tied to the noise or width 1, K 12. Submits only. Runs from its own checkout (gemss_testing_rb), so the running
# sec. 50.108 jobs in gemss_testing are not disturbed; python from that checkout's venv (same packages).
#   pilot (replicate 11, one start):  bash submit_a2battery_rb.sh pilot
#   battery (replicates 1-10, 5 starts): bash submit_a2battery_rb.sh battery [regex on the tag]
# On bayes.fel.zcu.cz (own slurm, partition main, no time limit; venv = the checkout's own, built by uv sync --frozen):
#   PART=main TLIM=0 PY=$HOME/amvi_compare/gemss_testing_rb/.venv/bin/python bash submit_a2battery_rb.sh pilot diabetes_one
# Results: ~/amvi_compare/results/a2_battery_rb/A2R_*.{csv,json}
set -u
MODE=${1:?pilot or battery}
ONLY=${2:-}
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing_rb/algorithm_comparison
R=$BASE/results/a2_battery_rb
L=$BASE/logs/a2_battery_rb
mkdir -p $R $L
git -C $BASE/gemss_testing_rb rev-parse --short HEAD > $R/CODE_COMMIT_$MODE
IDS=$L/jobids_$MODE.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; unset PYTHONPATH"
PY=${PY:-$BASE/gemss_testing/.venv/bin/python}
PART=${PART:-cpulong}
TLIM=${TLIM:-3-00:00:00}
TOPT=""; [[ "$TLIM" != 0 ]] && TOPT="-t $TLIM"
if [[ $MODE == pilot ]]; then REPS="11"; EACH=1; else REPS="1 2 3 4 5 6 7 8 9 10"; EACH=5; fi

for ds in preterm diabetes; do
  for sl in noise one; do
    for rep in $REPS; do
      tag=${ds}_${sl}_r${rep}
      [[ -n "$ONLY" && ! "$tag" =~ $ONLY ]] && continue
      id=$(sbatch -p $PART -c 1 --mem=16G $TOPT -J "a2r_$tag" -o "$L/A2R_${tag}_%j.out" --parsable --wrap \
        "$HDR; $PY diagnostics/a2_battery_rb.py --dataset $ds --reps $rep --slab $sl --K 12 --n-each $EACH --resume --out $R/A2R_$tag.csv") \
        && echo "$id $tag" >> $IDS || echo "FAILED $tag" >> $IDS
    done
  done
done
cat $IDS
