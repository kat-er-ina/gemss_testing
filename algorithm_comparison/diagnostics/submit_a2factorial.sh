#!/bin/bash
# Plan sec. 50.103: Mai et al.'s three modelling choices as a 2x2x2 factorial (a2_factorial.py) on the problems of
# sec. 50.98 (seeds 11-20, 15 and 20 features) and the three public data sets. Submits only.
# Packing: each combination costs about the problem's sec. 50.99 reference time (brepw + post, A2F_* files); a problem's
# 7 new combinations are split over jobs of at most ~12 h by that estimate (time noted per line; limit 24 h). The current
# combination (given-one-fixed: listed fit only, reruns sec. 50.102) rides with the first job of each problem.
# 112 jobs (the QOS allows 200 submitted per user). A job that hits its limit: resubmit its line; --resume keeps the
# finished combinations. Results: ~/amvi_compare/results/a2_factorial/A2X_*.{csv,json}
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/algorithm_comparison
R=$BASE/results/a2_factorial
L=$BASE/logs/a2_factorial
mkdir -p $R $L
git -C $BASE/gemss_testing rev-parse --short HEAD > $R/CODE_COMMIT
IDS=$L/jobids.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; unset PYTHONPATH"
PY="../.venv/bin/python"
ONLY=${1:-}                                                   # optional: submit only the tags matching this pattern

sub() {  # sub TAG DATASET "SEEDS" K GROUPSIZE "COMBINATIONS"
  [[ -n "$ONLY" && ! "$1" =~ $ONLY ]] && return
  local id
  id=$(sbatch -p cpu -c 1 --mem=6G -t 24:00:00 -J "a2x_$1" -o "$L/A2X_$1_%j.out" --parsable --wrap \
    "$HDR; $PY diagnostics/a2_factorial.py --dataset $2 --seeds $3 --K $4 --group-size $5 --combos $6 --resume --out $R/A2X_$1.csv") \
    && echo "$id $1" >> $IDS || echo "FAILED $1" >> $IDS
}

sub g4_K4_diabetes_s11_a diabetes 11 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 13.4 h
sub g4_K4_diabetes_s11_b diabetes 11 4 4 "int-one-int int-noise-fixed int-noise-int"  # 10.1 h
sub g4_K4_diabetes_s12_a diabetes 12 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 7.9 h
sub g4_K4_diabetes_s13_a diabetes 13 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 11.3 h
sub g4_K4_diabetes_s13_b diabetes 13 4 4 "int-one-int int-noise-fixed int-noise-int"  # 8.5 h
sub g4_K4_diabetes_s14_a diabetes 14 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 12.1 h
sub g4_K4_diabetes_s14_b diabetes 14 4 4 "int-one-fixed int-one-int"  # 8.1 h
sub g4_K4_diabetes_s14_c diabetes 14 4 4 "int-noise-fixed int-noise-int"  # 8.1 h
sub g4_K4_diabetes_s15_a diabetes 15 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 7.4 h
sub g4_K4_diabetes_s15_b diabetes 15 4 4 "int-one-int int-noise-fixed int-noise-int"  # 5.6 h
sub g4_K4_diabetes_s16_a diabetes 16 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 7.0 h
sub g4_K4_diabetes_s17_a diabetes 17 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 8.8 h
sub g4_K4_diabetes_s17_b diabetes 17 4 4 "int-one-int int-noise-fixed int-noise-int"  # 6.6 h
sub g4_K4_diabetes_s18_a diabetes 18 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 10.6 h
sub g4_K4_diabetes_s18_b diabetes 18 4 4 "int-one-int int-noise-fixed int-noise-int"  # 8.0 h
sub g4_K4_diabetes_s19_a diabetes 19 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 15.0 h
sub g4_K4_diabetes_s19_b diabetes 19 4 4 "int-one-fixed int-one-int"  # 10.0 h
sub g4_K4_diabetes_s19_c diabetes 19 4 4 "int-noise-fixed int-noise-int"  # 10.0 h
sub g4_K4_diabetes_s20_a diabetes 20 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 7.5 h
sub g4_K4_diabetes_s20_b diabetes 20 4 4 "int-one-int int-noise-fixed int-noise-int"  # 5.6 h
sub g3_K4_diabetes_given diabetes "11 12 13 14 15 16 17 18 19 20" 4 3 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 2.2 h
sub g3_K4_diabetes_int diabetes "11 12 13 14 15 16 17 18 19 20" 4 3 "int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 3.0 h
sub g4_K4_preterm_s11_a preterm 11 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 13.3 h
sub g4_K4_preterm_s11_b preterm 11 4 4 "int-one-fixed int-one-int"  # 8.9 h
sub g4_K4_preterm_s11_c preterm 11 4 4 "int-noise-fixed int-noise-int"  # 8.9 h
sub g4_K4_preterm_s12_a preterm 12 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 7.3 h
sub g4_K4_preterm_s12_b preterm 12 4 4 "int-one-int int-noise-fixed int-noise-int"  # 5.4 h
sub g4_K4_preterm_s13_a preterm 13 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 13.3 h
sub g4_K4_preterm_s13_b preterm 13 4 4 "int-one-int int-noise-fixed int-noise-int"  # 10.0 h
sub g4_K4_preterm_s14_a preterm 14 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 10.5 h
sub g4_K4_preterm_s14_b preterm 14 4 4 "int-one-fixed int-one-int"  # 7.0 h
sub g4_K4_preterm_s14_c preterm 14 4 4 "int-noise-fixed int-noise-int"  # 7.0 h
sub g4_K4_preterm_s15_a preterm 15 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 8.0 h
sub g4_K4_preterm_s15_b preterm 15 4 4 "int-one-int int-noise-fixed int-noise-int"  # 6.0 h
sub g4_K4_preterm_s16_a preterm 16 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 12.3 h
sub g4_K4_preterm_s16_b preterm 16 4 4 "int-one-int int-noise-fixed int-noise-int"  # 9.2 h
sub g4_K4_preterm_s17_a preterm 17 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 9.0 h
sub g4_K4_preterm_s17_b preterm 17 4 4 "int-one-int int-noise-fixed int-noise-int"  # 6.8 h
sub g4_K4_preterm_s18_a preterm 18 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 10.6 h
sub g4_K4_preterm_s18_b preterm 18 4 4 "int-one-int int-noise-fixed int-noise-int"  # 8.0 h
sub g4_K4_preterm_s19_a preterm 19 4 4 "given-one-fixed given-one-int given-noise-fixed"  # 11.9 h
sub g4_K4_preterm_s19_b preterm 19 4 4 "given-noise-int int-one-fixed"  # 11.9 h
sub g4_K4_preterm_s19_c preterm 19 4 4 "int-one-int int-noise-fixed"  # 11.9 h
sub g4_K4_preterm_s19_d preterm 19 4 4 "int-noise-int"  # 6.0 h
sub g4_K4_preterm_s20_a preterm 20 4 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 12.2 h
sub g4_K4_preterm_s20_b preterm 20 4 4 "int-one-fixed int-one-int"  # 8.1 h
sub g4_K4_preterm_s20_c preterm 20 4 4 "int-noise-fixed int-noise-int"  # 8.1 h
sub g3_K4_preterm_given preterm "11 12 13 14 15 16 17 18 19 20" 4 3 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 2.5 h
sub g3_K4_preterm_int preterm "11 12 13 14 15 16 17 18 19 20" 4 3 "int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 3.4 h
sub pub_K4_uscrime uscrime 0 4 1 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 1.1 h
sub pub_K4_college college 0 4 1 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 5.2 h
sub pub_K4_hitters_given hitters 0 4 1 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 5.5 h
sub pub_K4_hitters_int hitters 0 4 1 "int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 7.4 h
sub g4_K3_diabetes_s11_a diabetes 11 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 10.8 h
sub g4_K3_diabetes_s12_a diabetes 12 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 4.1 h
sub g4_K3_diabetes_s13_a diabetes 13 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 8.8 h
sub g4_K3_diabetes_s14_a diabetes 14 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 6.5 h
sub g4_K3_diabetes_s15_a diabetes 15 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 6.9 h
sub g4_K3_diabetes_s15_b diabetes 15 3 4 "int-one-int int-noise-fixed int-noise-int"  # 5.2 h
sub g4_K3_diabetes_s16_a diabetes 16 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 5.5 h
sub g4_K3_diabetes_s17_a diabetes 17 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 8.4 h
sub g4_K3_diabetes_s18_a diabetes 18 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 11.9 h
sub g4_K3_diabetes_s19_a diabetes 19 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 11.2 h
sub g4_K3_diabetes_s19_b diabetes 19 3 4 "int-one-int int-noise-fixed int-noise-int"  # 8.4 h
sub g4_K3_diabetes_s20_a diabetes 20 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 5.1 h
sub g3_K3_diabetes_given diabetes "11 12 13 14 15 16 17 18 19 20" 3 3 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 0.9 h
sub g3_K3_diabetes_int diabetes "11 12 13 14 15 16 17 18 19 20" 3 3 "int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 1.2 h
sub g4_K3_preterm_s11_a preterm 11 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 11.8 h
sub g4_K3_preterm_s12_a preterm 12 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 6.7 h
sub g4_K3_preterm_s13_a preterm 13 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 8.8 h
sub g4_K3_preterm_s14_a preterm 14 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 8.2 h
sub g4_K3_preterm_s14_b preterm 14 3 4 "int-one-int int-noise-fixed int-noise-int"  # 6.1 h
sub g4_K3_preterm_s15_a preterm 15 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 10.1 h
sub g4_K3_preterm_s16_a preterm 16 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 10.3 h
sub g4_K3_preterm_s16_b preterm 16 3 4 "int-one-int int-noise-fixed int-noise-int"  # 7.7 h
sub g4_K3_preterm_s17_a preterm 17 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 6.6 h
sub g4_K3_preterm_s18_a preterm 18 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 8.5 h
sub g4_K3_preterm_s19_a preterm 19 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed"  # 12.6 h
sub g4_K3_preterm_s19_b preterm 19 3 4 "int-one-int int-noise-fixed int-noise-int"  # 9.5 h
sub g4_K3_preterm_s20_a preterm 20 3 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 9.8 h
sub g3_K3_preterm_given preterm "11 12 13 14 15 16 17 18 19 20" 3 3 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 1.1 h
sub g3_K3_preterm_int preterm "11 12 13 14 15 16 17 18 19 20" 3 3 "int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 1.5 h
sub pub_K3_uscrime uscrime 0 3 1 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 0.5 h
sub pub_K3_college college 0 3 1 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 4.7 h
sub pub_K3_hitters hitters 0 3 1 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 6.1 h
sub g4_K2_diabetes_s11_a diabetes 11 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 2.4 h
sub g4_K2_diabetes_s12_a diabetes 12 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 1.8 h
sub g4_K2_diabetes_s13_a diabetes 13 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 2.4 h
sub g4_K2_diabetes_s14_a diabetes 14 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 3.5 h
sub g4_K2_diabetes_s15_a diabetes 15 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 2.9 h
sub g4_K2_diabetes_s16_a diabetes 16 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 1.7 h
sub g4_K2_diabetes_s17_a diabetes 17 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 3.9 h
sub g4_K2_diabetes_s18_a diabetes 18 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 2.6 h
sub g4_K2_diabetes_s19_a diabetes 19 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 7.0 h
sub g4_K2_diabetes_s20_a diabetes 20 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 1.7 h
sub g3_K2_diabetes_given diabetes "11 12 13 14 15 16 17 18 19 20" 2 3 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 0.3 h
sub g3_K2_diabetes_int diabetes "11 12 13 14 15 16 17 18 19 20" 2 3 "int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 0.3 h
sub g4_K2_preterm_s11_a preterm 11 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 4.2 h
sub g4_K2_preterm_s12_a preterm 12 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 2.5 h
sub g4_K2_preterm_s13_a preterm 13 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 2.6 h
sub g4_K2_preterm_s14_a preterm 14 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 3.9 h
sub g4_K2_preterm_s15_a preterm 15 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 3.3 h
sub g4_K2_preterm_s16_a preterm 16 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 5.7 h
sub g4_K2_preterm_s17_a preterm 17 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 2.3 h
sub g4_K2_preterm_s18_a preterm 18 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 4.8 h
sub g4_K2_preterm_s19_a preterm 19 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 8.4 h
sub g4_K2_preterm_s20_a preterm 20 2 4 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 4.5 h
sub g3_K2_preterm_given preterm "11 12 13 14 15 16 17 18 19 20" 2 3 "given-one-fixed given-one-int given-noise-fixed given-noise-int"  # 0.4 h
sub g3_K2_preterm_int preterm "11 12 13 14 15 16 17 18 19 20" 2 3 "int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 0.6 h
sub pub_K2_uscrime uscrime 0 2 1 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 0.3 h
sub pub_K2_college college 0 2 1 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 1.4 h
sub pub_K2_hitters hitters 0 2 1 "given-one-fixed given-one-int given-noise-fixed given-noise-int int-one-fixed int-one-int int-noise-fixed int-noise-int"  # 1.8 h

echo "submitted: $(grep -vc FAILED $IDS)  failed: $(grep -c FAILED $IDS)"
