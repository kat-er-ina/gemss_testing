#!/bin/bash
# Plan sec. 44: the paper's real-data table (tab:RQ2) with the feature selection inside the CV, next to the published
# protocol rerun in the same job. 3 datasets (diabetes, preterm; pcos = negative control) x 6 methods x 3 repetitions
# (rep 0 = the paper's folds). BB-SSL needs R (bb_ssl_bridge.R, packages in ~/R/bbssl_lib).
# Submits only. Results: ~/amvi_compare/results/rq2_honest/
# Argument F3J (sec. 50.39, user 2026-12-05: "go"): only the adopted classification default F3J_03, repetitions 0-9, and
# GEMSS_default repetitions 3-9 (0-2 are the sec. 44 jobs), on the three datasets; results in
# ~/amvi_compare/results/rq2_honest_f3j/ (51 jobs). Analysis: analyze_rq2_honest.py <rq2_honest> <rq2_honest_f3j>
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/algorithm_comparison
R=$BASE/results/rq2_honest
L=$BASE/logs/rq2_honest
mkdir -p $R $L
IDS=$L/jobids.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
RHDR="$HDR; . /etc/profile >/dev/null 2>&1; type module >/dev/null 2>&1 || . /opt/ohpc/admin/lmod/lmod/init/bash; \
export MODULEPATH=/opt/ohpc/pub/modulefiles; module load R/4.2.1-foss-2022a; export R_LIBS_USER=\$HOME/R/bbssl_lib; \
command -v Rscript || exit 3"
PY="../.venv/bin/python diagnostics/rq2_honest.py"

sub() {  # sub NAME TIME CMD
  local id
  id=$(sbatch -p cpu -c 1 --mem=8G -t "$2" -J "rq_$1" -o "$L/$1_%j.out" --parsable --wrap "$3") \
    && echo "$id $1" >> $IDS || echo "FAILED $1" >> $IDS
}

if [ "${1:-all}" = F3J ]; then
  R=$BASE/results/rq2_honest_f3j; mkdir -p $R
  for ds in diabetes preterm pcos; do
    for rep in 0 1 2 3 4 5 6 7 8 9; do
      t=${ds}_F3J_03_r$rep
      sub $t 12:00:00 "$HDR; unset PYTHONPATH; $PY --dataset $ds --method F3J_03 --rep $rep --out $R/$t.csv"
    done
    for rep in 3 4 5 6 7 8 9; do
      t=${ds}_GEMSS_default_r$rep
      sub $t 12:00:00 "$HDR; unset PYTHONPATH; $PY --dataset $ds --method GEMSS_default --rep $rep --out $R/$t.csv"
    done
  done
else
for ds in diabetes preterm pcos; do for meth in GEMSS_default RandLasso_ensemble EnumLasso Masking_logistic ALFESE_mi BBSSL; do
  for rep in 0 1 2; do
    t=${ds}_${meth}_r$rep
    h="$HDR"; [ $meth = BBSSL ] && h="$RHDR"
    sub $t 12:00:00 "$h; unset PYTHONPATH; $PY --dataset $ds --method $meth --rep $rep --out $R/$t.csv"
  done
done; done
fi
echo "submitted: $(grep -vc FAILED $IDS)  failed: $(grep -c FAILED $IDS)"
