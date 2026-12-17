#!/bin/bash
# Plan sec. 50.98: confirmation of the build-up alone on new problems (seeds 11-20) and three public data sets. Submits only.
#   20 features (groups of 4), K 2 3 4, 2 datasets x 10 seeds: early4w + brepw + post in one job (60); exact repair with
#     its 5 starts split over jobs as in sec. 50.87 (K 2: 5; K 3: 3 + 2; K 4: 2 + 2 + 1) (120)
#   15 features: one job per dataset and K, all arms, all seeds (6)
#   public sets: uscrime, college one job per K (6); hitters (19 features) exact repair apart (6)
# 198 jobs (the normal QOS takes 200 per user).
# Results: ~/amvi_compare/results/a2_new/A2F_*.{csv,json}
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/algorithm_comparison
R=$BASE/results/a2_new
L=$BASE/logs/a2_new
mkdir -p $R $L
git -C $BASE/gemss_testing rev-parse --short HEAD > $R/CODE_COMMIT
IDS=$L/jobids.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; unset PYTHONPATH"
PY="../.venv/bin/python"

sub() {  # sub TAG DATASET "SEEDS" K GROUPSIZE "ARMS" "STARTS"
  local id
  id=$(sbatch -p cpu -c 1 --mem=6G -t 24:00:00 -J "a2n_$1" -o "$L/A2F_$1_%j.out" --parsable --wrap \
    "$HDR; $PY diagnostics/a2_exact.py --fw --arms $6 --which $7 --dataset $2 --seeds $3 --K $4 --group-size $5 --out $R/A2F_$1.csv") \
    && echo "$id $1" >> $IDS || echo "FAILED $1" >> $IDS
}

ALL="0 1 2 3 4"; CHEAP="early4w brepw post"
for ds in diabetes preterm; do for s in $(seq 11 20); do
  for w in "0 1" "2 3" "4"; do sub g4_K4_${ds}_s${s}_repair_$(echo $w | tr -d ' ') $ds $s 4 4 repair "$w"; done
  for w in "0 1 2" "3 4"; do sub g4_K3_${ds}_s${s}_repair_$(echo $w | tr -d ' ') $ds $s 3 4 repair "$w"; done
  sub g4_K2_${ds}_s${s}_repair_01234 $ds $s 2 4 repair "$ALL"
  for K in 4 3 2; do sub g4_K${K}_${ds}_s${s}_cheap $ds $s $K 4 "$CHEAP" "$ALL"; done
done; done
for K in 4 3 2; do
  for ds in diabetes preterm; do sub g3_K${K}_${ds} $ds "$(seq -s ' ' 11 20)" $K 3 "repair $CHEAP" "$ALL"; done
  for ds in uscrime college; do sub pub_K${K}_${ds} $ds 0 $K 1 "repair $CHEAP" "$ALL"; done
  sub pub_K${K}_hitters_repair hitters 0 $K 1 repair "$ALL"; sub pub_K${K}_hitters_cheap hitters 0 $K 1 "$CHEAP" "$ALL"
done
echo "submitted: $(grep -vc FAILED $IDS)  failed: $(grep -c FAILED $IDS)"
