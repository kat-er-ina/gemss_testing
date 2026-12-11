#!/bin/bash
# Plan sec. 50.77: penalty on identical supports (B1') in GEMSS-pm on the sec. 50.73 battery, lambda 1 3 10 30.
# Regression: semireg, learned noise, seeds 1-10; classification: semi seeds 1-10, real seeds 1-5; both datasets.
# One job per (lambda, dataset, labels): 24 jobs. Needs ~/amvi_compare/gemss (data). Submits only.
# Results: ~/amvi_compare/results/battery_pm_dup/PM_*.csv
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/algorithm_comparison
R=$BASE/results/battery_pm_dup
L=$BASE/logs/battery_pm_dup
mkdir -p $R $L
git -C $BASE/gemss_testing rev-parse --short HEAD > $R/CODE_COMMIT
IDS=$L/jobids.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; unset PYTHONPATH"
PY="../.venv/bin/python"
SO="$PY diagnostics/shootout.py --method gemsspm --pm-K 12 --pm-tau 1"

sub() {  # sub NAME TIME CMD
  local id
  id=$(sbatch -p cpu -c 1 --mem=4G -t "$2" -J "dup_$1" -o "$L/$1_%j.out" --parsable --wrap "$3") \
    && echo "$id $1" >> $IDS || echo "FAILED $1" >> $IDS
}

for lam in 1 3 10 30; do for ds in diabetes preterm; do
  t=PM_${ds}_semireg_K12_tau1_learn_dup$lam
  sub $t 6:00:00 "$HDR; $SO --dataset $ds --labels semireg --pm-sigma learn --pm-dup $lam --seeds $(seq -s ' ' 1 10) --out $R/$t.csv"
  t=PM_${ds}_semi_K12_tau1_dup$lam
  sub $t 10:00:00 "$HDR; $SO --dataset $ds --labels semi --pm-dup $lam --seeds $(seq -s ' ' 1 10) --out $R/$t.csv"
  t=PM_${ds}_real_K12_tau1_dup$lam
  sub $t 8:00:00 "$HDR; $SO --dataset $ds --labels real --pm-dup $lam --seeds $(seq -s ' ' 1 5) --out $R/$t.csv"
done; done
echo "submitted: $(grep -vc FAILED $IDS)  failed: $(grep -c FAILED $IDS)"
