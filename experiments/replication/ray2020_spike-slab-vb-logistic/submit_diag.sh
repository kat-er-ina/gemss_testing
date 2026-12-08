#!/bin/bash
# Diagnostic runs (PREDICTION_empirical-prior.md, PREDICTION_sigma-sign.md): Test 0, data sets 0-199 in 10 chunks.
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/experiments/replication/ray2020_spike-slab-vb-logistic
R=$BASE/results/replication/ray2020_diag
L=$BASE/logs/replication
mkdir -p $R $L
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; \
. /etc/profile >/dev/null 2>&1; type module >/dev/null 2>&1 || . /opt/ohpc/admin/lmod/lmod/init/bash; \
export MODULEPATH=/opt/ohpc/pub/modulefiles; module load R/4.2.1-foss-2022a; export R_LIBS_USER=\$HOME/R/lib-4.2.1; \
command -v Rscript || exit 3; unset PYTHONPATH"
for c in $(seq 0 9); do
  r0=$((20 * c)); r1=$((20 * c + 19)); tag=DIAG_r$(printf %03d $r0)
  id=$(sbatch -p cpu -c 1 --mem=4G -t 3:00:00 -J rep_$tag -o "$L/${tag}_%j.out" --parsable \
       --wrap "$HDR; ../../../.venv/bin/python diag_rep.py --reps $(seq -s ' ' $r0 $r1) --free-reps 50 --out $R/$tag.csv") \
    && echo "$id $tag" >> $L/jobids.txt || echo "FAILED $tag" >> $L/jobids.txt
done
echo "submitted: $(grep -vc FAILED $L/jobids.txt)  failed: $(grep -c FAILED $L/jobids.txt)"
