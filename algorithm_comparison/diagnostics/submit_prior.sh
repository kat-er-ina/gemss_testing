#!/bin/bash
# Plan sec. 50: the prior as a design choice. Semi-synthetic (SuSiE protocol on the real X) full-data fits, F3J,
# D in {S, 10}; the paired partners are sec. 46 (sss estimator, spike 0.1) and sec. 47 X32 (exact sss, spike 0.1).
#   T   Student-t pilot: diabetes X, S {1,3,5} x PVE {0.3,0.6}, replicates 1-10, df {1,3} x scale {1,0.1,0.01}
#   1   stage 1a: diabetes and PCOS X, S {1,3,5,10} x PVE {0.3,0.6}, replicates 1-20, seven variants:
#       sss estimator spike 0.03/0.01, exact sss spike 0.03/0.01, standard ss (slab weight D/p) spike 0.1/0.03/0.01
#   T1  stage 1a for Student-t (user 2026-11-22: "keep testing student"): the stage-1a grid, df {1,3} x scale
#       {0.03,0.01,0.003} (the pilot's best scale 0.01 was at the edge of its grid)
#   B   stage 1b: RQ1 benchmark (prior_rq1.py, E1c setting, seeds 1-25), all stage-1 variants incl. Student-t
#   E   sec. 50.4, empirical-Bayes Student-t (scale fitted inside the loop, started wide at 1): stage-1a grid (PE_*)
#       and RQ1 (B_student_eb*), three variants: scale only with df 3, scale only with df 1, df and scale (df <= 10)
#   C   stage 1c (sec. 50.6, user 2026-11-22: "ok go"): seven designs x six priors, seeds 1-25 (prior_rq1.py):
#       distinct blocks, latent rank 5, latent rank 10, block-equicorrelation, distinct classification, latent rank-2
#       classification, latent rank 2 at p 1000; priors: estimator 0.1 (shipped) and 0.03, exact 0.03, Student-t
#       df 3 scale 0.01, EB-scale Student-t df 3 (start 1), ss 0.03
#   D   sec. 50.8 diagnosis (user 2026-11-23: "investigate 2"): distinct design, 4 priors (estimator 0.03, exact 0.03,
#       ss 0.03, EB-scale Student-t) x start {default, planted} x noise {unit, eb, oracle}, seeds 1-25
#   F   sec. 50.10 likelihood tempering towards an external noise estimate (user 2026-11-26: "go"): distinct design,
#       random start, 3 priors (exact 0.03, ss 0.03, EB-scale Student-t) x noise {lasso (fixed at the CV-lasso
#       estimate), temper-lasso (1 -> CV-lasso over 4000 of 6000 steps), temper-oracle (ceiling)}, seeds 1-25; the
#       unit and fixed-oracle partners are the D jobs
#   G   sec. 50.12 the paper's RQ1 methods on the distinct design (user 2026-11-29: "yes, go"): tuned_compare.py
#       --structure distinct, seeds 1-25, each method over its own grid: GEMSSjoint (published GEMSS, K grid), ALFESE,
#       MASK, ENS (3000 restarts), ENUM; GEMSSjoint / ENS in 5 chunks of 5 seeds
#   H   sec. 50.14 the same five fast methods (no BB-SSL) on the four stage-1c regression designs (user 2026-11-29:
#       "go"): latent rank 5, latent rank 10, block-equicorrelation, latent rank 2 at p 1000; seeds 1-25 (same data as
#       the C jobs); one job per method at p 200, GEMSSjoint / ENS in 5 chunks of 5 seeds at p 1000
#   GB  sec. 50.12 BB-SSL: one job per seed, 23 h (a single fit at lambda0 = 5 takes > 13 min on this design, so the
#       first 5-seed chunks of G would have hit 12 h; they were cancelled before any fit finished)
#   J   sec. 50.18 noise (and spike width) as per-component latents (user 2026-11-30: "build and test"): the five
#       regression designs of the regime map x {fixed, prop, free} x spike {0.03, 0.1}, seeds 1-25 (prior_rq1.py
#       --latent, sss estimator, F3J); the unit-noise partners are the C_*_mc_0.03 / C_*_mc_0.1 jobs (same data)
#   K   sec. 50.20 the default decided by data (user 2026-11-30: "go"): F3J candidates (unit noise at spike 0.03 / 0.1,
#       width proportional to the learned noise at tau 0.03) on fresh seeds 26-50, the five regime-map designs plus the
#       paper's RQ1 design (latent r2, p 200); the published code at spike 0.1 / 0.03 on RQ1 (seeds 1-25 to choose K,
#       26-50 to evaluate). The published code's fresh-seed runs on the five designs are the I jobs.
#   L   sec. 50.22 the units test (user 2026-12-01: "go"): F3J spike 0.03 / unit noise with y x {0.1, 0.3, 3, 10}, on
#       y / sd(y), and the width proportional to the learned noise on y / sd(y); six designs, seeds 26-50 (y x 1 = K)
#   M   sec. 50.24 the (scale, ratio) map on y / sd(y) (user 2026-12-01: "go"): default, sigma = 0.5 / 2 sd(y), ratio
#       learned per component / shared (sigma = sd y), sigma learned shared (ratio 0.03), both learned shared; six
#       designs, fresh seeds 51-75
#   N   sec. 50.26 factorial (user 2026-12-01: "go for factorial design"): structure {latent r2, equicorr, distinct} x
#       p {200, 1000, 5000} x response noise s {0, 0.3, 1}, candidates def / scale_sh / ratio_sh on y / sd(y), fresh
#       seeds 76-100 (81 jobs)
#   O   sec. 50.28 sample-size sweep (user 2026-12-02: "test with different n"): p 1000, structure {latent r2, equicorr,
#       distinct} x n {50, 200, 500} x response noise s {0.3, 1}, candidates def / scale_sh / ratio_sh on y / sd(y),
#       fresh seeds 101-125 (54 jobs)
#   P   sec. 50.30 classification (user 2026-12-03: "adopt the learned ratio. Test classification"): the sec. 50.26
#       factorial with binarised labels (structure x p {200, 1000, 5000} x label noise s {0, 0.3, 1}, n 100),
#       candidates fix03 / fix10 (fixed spike 0.03 / 0.1) / ratio_sh (sigma 1, spike learned, shared), fresh seeds
#       126-150 (81 jobs)
#   Q   sec. 50.32 classification sample-size sweep (user 2026-12-04: "go"): p 200, structure x n {400, 1000} x label
#       noise s {0, 0.3, 1}, the sec. 50.30 candidates, seeds 126-150 (n 100 = the P p-200 cells; 54 jobs). At n 400
#       every cell is separable, at n 1000 five are not (diagnostics/separability.py)
#   S   sec. 50.34 information scaling (user 2026-12-04: "go"): learned spike (ratio_sh) on the 27 classification
#       cells at p 200 (n 100/400/1000; reruns that save the information at the fit) and the adopted regression
#       method on the same generator, structure and response noise at n {25, 50, 100, 400, 1000}; seeds 126-150
#       (72 jobs)
#   V   sec. 50.36 true-noise test (user 2026-12-04: "go"): the adopted regression method with sigma fixed at the oracle
#       noise instead of sd(y), p 200, structure x n {100, 400, 1000} x response noise {0.3, 1}, seeds 126-150; the
#       sigma = sd(y) partners are the S_reg runs (18 jobs)
#   W   sec. 50.38 joint vs independent fits under the adopted defaults (user 2026-12-05: "go"): the 45 regression
#       cells of N and O (adopted method: learned ratio shared, sigma = sd y; independent arm: 12 fits, each with its
#       own learned ratio) and the 45 classification cells of P and Q (fixed spike 0.03, Bernoulli; both arms), fresh
#       seeds 151-175, arms F3J / F3Ens (prior_rq1.py --arm; 180 jobs)
#   WR  sec. 50.38 real data: diabetes D {10, 7}, preterm D {10, 2}, arabidopsis D 10 (D 7 / 2 = the sec. 43 choices,
#       not re-chosen), spike 0.03, 1/L step rule, torch seeds 1-20, arms F3J / F3Ens (realdata_pairs.py; 10 jobs).
#       Needs ~/amvi_compare/gemss (data) as submit_real.sh
#   CC  sec. 50.43 why at most one coefficient per component outside the spike on real data (user 2026-12-05: "go"):
#       core_padding.py count, prior {mc, exact, ss} x spike {0.01, 0.03, 0.1} x {diabetes, preterm} x labels
#       {real (torch seeds 1-5), semi (5 planted effects, replicates 1-10)}; results ~/amvi_compare/results/core_count/
#       (36 jobs)
#   CS  sec. 50.45 does the one-coefficient cap come from the estimator's 100 random supports? (user 2026-12-06: "run the
#       test"): shipped prior, spike 0.03, 1 000 and 10 000 supports (sample_more_priors_coeff 10 / 100), the CC data
#       (diabetes, preterm; real seeds 1-5, semi replicates 1-10); the 100-support partners are CC_*_mc_0.03 (8 jobs)
#   CE  sec. 50.47 slab width (option E; user 2026-12-06: "cheap tests first ... run tests for all columns"): priors
#       {mc, exact, ss} x slab s.d. {3, 1} at spike 0.03, plus exact at spike 0.01; the CC data; slab 32 = the CC runs
#       (32 jobs)
#   CL  sec. 50.48 spike-and-slab LASSO prior (option D): lam0 {47.1, 141.4} (Laplace spike s.d. 0.03 / 0.01) x lam1 {1, 0.1}
#       (slab s.d. 1.4 / 14), theta = D / p, kink smoothed at the spike scale (eps = 1 / lam0); the CC data (16 jobs)
#   CW  sec. 50.51 slab sweep for the per-coordinate priors (user 2026-12-06: "go"): ss at spike 0.03 x slab {0.5, 2} and at
#       spike 0.01 x slab {0.5, 1, 2}; SSL lam0 {47.1, 141.4} x lam1 {0.5, 2}; the CC data (36 jobs)
#   SH  sec. 50.53 shootout of the untested options (user 2026-12-06: "go"): classification (real + semi labels) and a
#       regression arm (semireg labels) on the CC X matrices; ours: MOM slab tau {0.5, 1} (small start), plus in regression
#       the adopted default, ss 0.03/1, SSL 141.4/{1, 2}; references: susieR, sparsevb, amvi (regression, sigma parity /
#       oracle), L0 gates (42 jobs). Needs sparsevb in ~/R/lib-4.2.1 and the amvi repository in ~/amvi_compare
#   XC  sec. 50.55 full classification evaluation of the SSL candidates (user 2026-12-06: "C for sure, if you can use
#       time while building, do it"): the 45 classification cells of W (P + Q), seeds 151-175; adopted default F3J
#       (rerun with cores), SSL 141.4/1 F3J and F3Ens, SSL 141.4/2 F3J (180 jobs)
# Usage: submit_prior.sh T|1|T1|B|E|C|D|F|G|GB|H|I|J|K|L|M|N|O|P|Q|S|V|W|WR|CC|CS|CE|CL|CW|SH|XC   (submits only). Results: ~/amvi_compare/results/prior/
set -u
BASE=$HOME/amvi_compare
G=$BASE/gemss_testing/algorithm_comparison
R=$BASE/results/prior
L=$BASE/logs/prior
mkdir -p $R $L
IDS=$L/jobids.txt
HDR="echo host=\$(hostname); cd $G; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; unset PYTHONPATH"
RHDR="$HDR; . /etc/profile >/dev/null 2>&1; type module >/dev/null 2>&1 || . /opt/ohpc/admin/lmod/lmod/init/bash; \
export MODULEPATH=/opt/ohpc/pub/modulefiles; module load R/4.2.1-foss-2022a; export R_LIBS_USER=\$HOME/R/bbssl_lib; \
command -v Rscript || exit 3; unset PYTHONPATH"
PY="../.venv/bin/python diagnostics/d_select.py semi --no-cv --arm F3J"

sub() {  # sub NAME TIME CMD
  local id
  id=$(sbatch -p cpu -c 1 --mem=6G -t "$2" -J "pr_$1" -o "$L/$1_%j.out" --parsable --wrap "$3") \
    && echo "$id $1" >> $IDS || echo "FAILED $1" >> $IDS
}
dlist() { [ "$1" = 10 ] && echo 10 || echo "$1 10"; }

case "${1:-}" in
T)
  for S in 1 3 5; do for v in 0.3 0.6; do for df in 1 3; do for sc in 1 0.1 0.01; do
    t=T_diabetes_S${S}_pve${v}_df${df}_sc${sc}
    sub $t 3:00:00 "$HDR; $PY --prior student --t-df $df --t-scale $sc --xdata diabetes --S $S --pve $v \
      --D $(dlist $S) --reps $(seq -s ' ' 1 10) --out $R/$t.csv"
  done; done; done; done ;;
1)
  for x in diabetes pcos; do for S in 1 3 5 10; do for v in 0.3 0.6; do
    for spec in "mc 0.03" "mc 0.01" "exact 0.03" "exact 0.01" "ss 0.1" "ss 0.03" "ss 0.01"; do
      set -- $spec; pr=$1; sp=$2
      [ $pr = exact ] && tl=12:00:00 || tl=3:00:00
      t=P_${x}_S${S}_pve${v}_${pr}_sp${sp}
      sub $t $tl "$HDR; $PY --prior $pr --var-spike $sp --xdata $x --S $S --pve $v --D $(dlist $S) \
        --reps $(seq -s ' ' 1 20) --out $R/$t.csv"
    done
  done; done; done ;;
T1)
  for x in diabetes pcos; do for S in 1 3 5 10; do for v in 0.3 0.6; do for df in 1 3; do for sc in 0.03 0.01 0.003; do
    t=PT_${x}_S${S}_pve${v}_df${df}_sc${sc}
    sub $t 3:00:00 "$HDR; $PY --prior student --t-df $df --t-scale $sc --xdata $x --S $S --pve $v --D $(dlist $S) \
      --reps $(seq -s ' ' 1 20) --out $R/$t.csv"
  done; done; done; done; done ;;
B)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --seeds $(seq -s ' ' 1 25)"
  for spec in "mc 0.1" "mc 0.03" "mc 0.01" "exact 0.1" "exact 0.03" "exact 0.01" "ss 0.1" "ss 0.03" "ss 0.01"; do
    set -- $spec; [ $1 = exact ] && tl=12:00:00 || tl=3:00:00
    t=B_$1_sp$2; sub $t $tl "$HDR; $RQ --prior $1 --var-spike $2 --out $R/$t.csv"
  done
  for df in 1 3; do for sc in 0.03 0.01 0.003; do
    t=B_student_df${df}_sc${sc}; sub $t 3:00:00 "$HDR; $RQ --prior student --t-df $df --t-scale $sc --out $R/$t.csv"
  done; done ;;
E)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --seeds $(seq -s ' ' 1 25)"
  for spec in "scale 3" "scale 1" "both 3"; do
    set -- $spec; eb=$1; df=$2
    for x in diabetes pcos; do for S in 1 3 5 10; do for v in 0.3 0.6; do
      t=PE_${x}_S${S}_pve${v}_eb${eb}_df${df}
      sub $t 3:00:00 "$HDR; $PY --prior student --t-eb $eb --t-df $df --t-scale 1 --xdata $x --S $S --pve $v \
        --D $(dlist $S) --reps $(seq -s ' ' 1 20) --out $R/$t.csv"
    done; done; done
    t=B_student_eb${eb}_df${df}; sub $t 3:00:00 "$HDR; $RQ --prior student --t-eb $eb --t-df $df --t-scale 1 --out $R/$t.csv"
  done ;;
C)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --seeds $(seq -s ' ' 1 25)"
  for design in "distinct|--generator distinct" "latr5|--generator latent --rank 5" "latr10|--generator latent --rank 10" \
                "equicorr|--generator equicorr" "distinctcls|--generator distinct --binarize" \
                "latr2cls|--generator latent --binarize" "latr2p1000|--generator latent --p 1000"; do
    dn=${design%%|*}; dargs=${design#*|}
    for spec in "mc_0.1|--prior mc --var-spike 0.1" "mc_0.03|--prior mc --var-spike 0.03" \
                "exact_0.03|--prior exact --var-spike 0.03" "t_df3_sc0.01|--prior student --t-df 3 --t-scale 0.01" \
                "teb_df3|--prior student --t-eb scale --t-df 3 --t-scale 1" "ss_0.03|--prior ss --var-spike 0.03"; do
      vn=${spec%%|*}; vargs=${spec#*|}
      case $vn in exact*) tl=12:00:00 ;; *) tl=3:00:00 ;; esac
      [ $dn = latr2p1000 ] && { case $vn in exact*) tl=23:00:00 ;; *) tl=8:00:00 ;; esac; }
      t=C_${dn}_${vn}; sub $t $tl "$HDR; $RQ $dargs $vargs --out $R/$t.csv"
    done
  done ;;
D)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --generator distinct --seeds $(seq -s ' ' 1 25)"
  for spec in "mc_0.03|--prior mc --var-spike 0.03" "exact_0.03|--prior exact --var-spike 0.03" \
              "ss_0.03|--prior ss --var-spike 0.03" "teb_df3|--prior student --t-eb scale --t-df 3 --t-scale 1"; do
    vn=${spec%%|*}; vargs=${spec#*|}
    case $vn in exact*) tl=12:00:00 ;; *) tl=3:00:00 ;; esac
    for init in default planted; do for nz in unit eb oracle; do
      t=D_${vn}_${init}_${nz}; sub $t $tl "$HDR; $RQ $vargs --init $init --noise $nz --out $R/$t.csv"
    done; done
  done ;;
F)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --generator distinct --init default --temper-T 4000 --seeds $(seq -s ' ' 1 25)"
  for spec in "exact_0.03|--prior exact --var-spike 0.03" "ss_0.03|--prior ss --var-spike 0.03" \
              "teb_df3|--prior student --t-eb scale --t-df 3 --t-scale 1"; do
    vn=${spec%%|*}; vargs=${spec#*|}
    case $vn in exact*) tl=12:00:00 ;; *) tl=3:00:00 ;; esac
    for nz in lasso temper-lasso temper-oracle; do
      t=F_${vn}_${nz}; sub $t $tl "$HDR; $RQ $vargs --noise $nz --out $R/$t.csv"
    done
  done ;;
G)
  TC="../.venv/bin/python diagnostics/tuned_compare.py --structure distinct --torchseed"
  for meth in ALFESE MASK ENUM; do
    t=G_${meth}; sub $t 3:00:00 "$HDR; $TC --method $meth --seeds $(seq -s ' ' 1 25) --out $R/$t.csv"
  done
  for meth in GEMSSjoint ENS; do
    case $meth in GEMSSjoint) tl=6:00:00; h="$HDR" ;; ENS) tl=4:00:00; h="$HDR" ;; esac
    for c in 1 2 3 4 5; do
      t=G_${meth}_c$c; sub $t $tl "$h; $TC --method $meth --seeds $(seq -s ' ' $((5*c-4)) $((5*c))) --out $R/$t.csv"
    done
  done ;;
GB)
  TC="../.venv/bin/python diagnostics/tuned_compare.py --structure distinct --torchseed"
  for s in $(seq 1 25); do
    t=G_BBSSL_s$s; sub $t 23:00:00 "$RHDR; $TC --method BBSSL --seeds $s --out $R/$t.csv"
  done ;;
H)
  TC="../.venv/bin/python diagnostics/tuned_compare.py --torchseed"
  for design in "latr5|--structure latent --rank 5" "latr10|--structure latent --rank 10" \
                "equicorr|--structure equicorr" "latr2p1000|--structure latent --p 1000"; do
    dn=${design%%|*}; dargs=${design#*|}
    for meth in ALFESE MASK ENUM GEMSSjoint ENS; do
      if [ $dn = latr2p1000 ] && { [ $meth = GEMSSjoint ] || [ $meth = ENS ]; }; then
        for c in 1 2 3 4 5; do
          t=H_${dn}_${meth}_c$c
          sub $t 12:00:00 "$HDR; $TC $dargs --method $meth --seeds $(seq -s ' ' $((5*c-4)) $((5*c))) --out $R/$t.csv"
        done
      else
        case $meth in GEMSSjoint) tl=6:00:00 ;; ENS) tl=4:00:00 ;; *) tl=3:00:00 ;; esac
        [ $dn = latr2p1000 ] && tl=6:00:00
        t=H_${dn}_${meth}; sub $t $tl "$HDR; $TC $dargs --method $meth --seeds $(seq -s ' ' 1 25) --out $R/$t.csv"
      fi
    done
  done ;;
I)
  # plan sec. 50.16: confirmatory regime map. Fresh seeds 26-50 for every method (full grids; the analysis uses the
  # settings chosen on seeds 1-25 in sec. 50.13/50.15); GEMSS at spike 0.03 also on seeds 1-25 to choose its K.
  TC="../.venv/bin/python diagnostics/tuned_compare.py --torchseed"
  S1=$(seq -s ' ' 1 25); S2=$(seq -s ' ' 26 50); S12=$(seq -s ' ' 1 50)
  for design in "distinct|--structure distinct" "latr5|--structure latent --rank 5" \
                "latr10|--structure latent --rank 10" "equicorr|--structure equicorr" \
                "latr2p1000|--structure latent --p 1000"; do
    dn=${design%%|*}; dargs=${design#*|}
    for meth in ALFESE MASK ENUM; do
      t=I_${dn}_${meth}; tl=3:00:00; [ $dn = latr2p1000 ] && tl=6:00:00
      sub $t $tl "$HDR; $TC $dargs --method $meth --seeds $S2 --out $R/$t.csv"
    done
    if [ $dn = latr2p1000 ]; then
      for c in 1 2 3 4 5; do
        t=I_${dn}_ENS_c$c
        sub $t 12:00:00 "$HDR; $TC $dargs --method ENS --seeds $(seq -s ' ' $((21+5*c)) $((25+5*c))) --out $R/$t.csv"
      done
      t=I_${dn}_GEMSS10; sub $t 8:00:00 "$HDR; $TC $dargs --method GEMSSjoint --seeds $S2 --out $R/$t.csv"
      t=I_${dn}_GEMSS03_sel; sub $t 8:00:00 "$HDR; $TC $dargs --method GEMSSjoint --var-spike 0.03 --seeds $S1 --out $R/$t.csv"
      t=I_${dn}_GEMSS03; sub $t 8:00:00 "$HDR; $TC $dargs --method GEMSSjoint --var-spike 0.03 --seeds $S2 --out $R/$t.csv"
    else
      t=I_${dn}_ENS; sub $t 4:00:00 "$HDR; $TC $dargs --method ENS --seeds $S2 --out $R/$t.csv"
      t=I_${dn}_GEMSS10; sub $t 6:00:00 "$HDR; $TC $dargs --method GEMSSjoint --seeds $S2 --out $R/$t.csv"
      t=I_${dn}_GEMSS03; sub $t 8:00:00 "$HDR; $TC $dargs --method GEMSSjoint --var-spike 0.03 --seeds $S12 --out $R/$t.csv"
    fi
  done
  t=I_distinct_BBSSL   # distinct only, at its setting chosen on seeds 1-25 (sec. 50.13)
  sub $t 6:00:00 "$RHDR; $TC --structure distinct --method BBSSL --hp \"{'l0': 10, 'l1': 0.5}\" --seeds $S2 --out $R/$t.csv" ;;
J)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --seeds $(seq -s ' ' 1 25)"
  for design in "distinct|--generator distinct" "latr5|--generator latent --rank 5" "latr10|--generator latent --rank 10" \
                "equicorr|--generator equicorr" "latr2p1000|--generator latent --p 1000"; do
    dn=${design%%|*}; dargs=${design#*|}
    tl=2:00:00; [ $dn = latr2p1000 ] && tl=6:00:00
    for w in fixed prop free; do for s in 0.03 0.1; do
      t=J_${dn}_${w}_${s}; sub $t $tl "$HDR; $RQ $dargs --var-spike $s --latent $w --out $R/$t.csv"
    done; done
  done ;;
K)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --seeds $(seq -s ' ' 26 50)"
  for design in "distinct|--generator distinct" "latr5|--generator latent --rank 5" "latr10|--generator latent --rank 10" \
                "equicorr|--generator equicorr" "latr2p1000|--generator latent --p 1000" "rq1|--generator latent"; do
    dn=${design%%|*}; dargs=${design#*|}
    tl=2:00:00; [ $dn = latr2p1000 ] && tl=6:00:00
    for spec in "unit03|--var-spike 0.03" "unit10|--var-spike 0.1" "prop03|--var-spike 0.03 --latent prop"; do
      t=K_${dn}_${spec%%|*}; sub $t $tl "$HDR; $RQ $dargs ${spec#*|} --out $R/$t.csv"
    done
  done
  TC="../.venv/bin/python diagnostics/tuned_compare.py --torchseed --structure latent --method GEMSSjoint"
  S1=$(seq -s ' ' 1 25); S2=$(seq -s ' ' 26 50)
  t=K_rq1_GEMSS10_sel; sub $t 8:00:00 "$HDR; $TC --seeds $S1 --out $R/$t.csv"
  t=K_rq1_GEMSS10;     sub $t 8:00:00 "$HDR; $TC --seeds $S2 --out $R/$t.csv"
  t=K_rq1_GEMSS03_sel; sub $t 8:00:00 "$HDR; $TC --var-spike 0.03 --seeds $S1 --out $R/$t.csv"
  t=K_rq1_GEMSS03;     sub $t 8:00:00 "$HDR; $TC --var-spike 0.03 --seeds $S2 --out $R/$t.csv" ;;
L)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --var-spike 0.03 --seeds $(seq -s ' ' 26 50)"
  for design in "distinct|--generator distinct" "latr5|--generator latent --rank 5" "latr10|--generator latent --rank 10" \
                "equicorr|--generator equicorr" "latr2p1000|--generator latent --p 1000" "rq1|--generator latent"; do
    dn=${design%%|*}; dargs=${design#*|}
    tl=2:00:00; [ $dn = latr2p1000 ] && tl=6:00:00
    for c in 0.1 0.3 3 10; do
      t=L_${dn}_unit03_x$c; sub $t $tl "$HDR; $RQ $dargs --y-mult $c --out $R/$t.csv"
    done
    t=L_${dn}_unit03_std; sub $t $tl "$HDR; $RQ $dargs --y-std --out $R/$t.csv"
    t=L_${dn}_prop03_std; sub $t $tl "$HDR; $RQ $dargs --y-std --latent prop --out $R/$t.csv"
  done ;;
M)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --var-spike 0.03 --y-std --seeds $(seq -s ' ' 51 75)"
  for design in "distinct|--generator distinct" "latr5|--generator latent --rank 5" "latr10|--generator latent --rank 10" \
                "equicorr|--generator equicorr" "latr2p1000|--generator latent --p 1000" "rq1|--generator latent"; do
    dn=${design%%|*}; dargs=${design#*|}
    tl=2:00:00; [ $dn = latr2p1000 ] && tl=6:00:00
    for spec in "def|" "sc0.5|--y-mult 2" "sc2|--y-mult 0.5" "ratio_pc|--latent ratio --latent-noise fixed" \
                "ratio_sh|--latent ratio --latent-noise fixed --latent-shared" "scale_sh|--latent prop --latent-shared" \
                "both_sh|--latent ratio --latent-shared"; do
      t=M_${dn}_${spec%%|*}; sub $t $tl "$HDR; $RQ $dargs ${spec#*|} --out $R/$t.csv"
    done
  done ;;
N)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --var-spike 0.03 --y-std --seeds $(seq -s ' ' 76 100)"
  for st in "lat|--generator latent" "equi|--generator equicorr" "dist|--generator distinct"; do
    for p in ${2:-200 1000 5000}; do      # optional 2nd argument: only these p (sec. 50.26 rerun after disk full)
      tl=2:00:00; [ $p = 1000 ] && tl=6:00:00; [ $p = 5000 ] && tl=16:00:00
      for sn in 0 0.3 1; do
        for spec in "def|" "scale_sh|--latent prop --latent-shared" "ratio_sh|--latent ratio --latent-noise fixed --latent-shared"; do
          t=N_${st%%|*}_p${p}_s${sn}_${spec%%|*}
          sub $t $tl "$HDR; $RQ ${st#*|} --p $p --y-noise $sn ${spec#*|} --out $R/$t.csv"
        done
      done
    done
  done ;;
O)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --var-spike 0.03 --y-std --p 1000 --seeds $(seq -s ' ' 101 125)"
  for st in "lat|--generator latent" "equi|--generator equicorr" "dist|--generator distinct"; do
    for n in 50 200 500; do
      tl=3:00:00
      for sn in 0.3 1; do
        for spec in "def|" "scale_sh|--latent prop --latent-shared" "ratio_sh|--latent ratio --latent-noise fixed --latent-shared"; do
          t=O_${st%%|*}_n${n}_s${sn}_${spec%%|*}
          sub $t $tl "$HDR; $RQ ${st#*|} --n $n --y-noise $sn ${spec#*|} --out $R/$t.csv"
        done
      done
    done
  done ;;
P)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --binarize --seeds $(seq -s ' ' 126 150)"
  for st in "lat|--generator latent" "equi|--generator equicorr" "dist|--generator distinct"; do
    for p in ${2:-200 1000 5000}; do      # optional 2nd argument: only these p
      tl=2:00:00; [ $p = 1000 ] && tl=6:00:00; [ $p = 5000 ] && tl=16:00:00
      for sn in 0 0.3 1; do
        for spec in "fix03|--var-spike 0.03" "fix10|--var-spike 0.1" "ratio_sh|--var-spike 0.03 --latent ratio --latent-noise fixed --latent-shared"; do
          t=P_${st%%|*}_p${p}_s${sn}_${spec%%|*}
          sub $t $tl "$HDR; $RQ ${st#*|} --p $p --y-noise $sn ${spec#*|} --out $R/$t.csv"
        done
      done
    done
  done ;;
Q)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --binarize --p 200 --seeds $(seq -s ' ' 126 150)"
  for st in "lat|--generator latent" "equi|--generator equicorr" "dist|--generator distinct"; do
    for n in ${2:-400 1000}; do           # optional 2nd argument: only these n
      tl=2:00:00                        # pilot: ~5 s per fit at n 1000 (local)
      for sn in 0 0.3 1; do
        for spec in "fix03|--var-spike 0.03" "fix10|--var-spike 0.1" "ratio_sh|--var-spike 0.03 --latent ratio --latent-noise fixed --latent-shared"; do
          t=Q_${st%%|*}_n${n}_s${sn}_${spec%%|*}
          sub $t $tl "$HDR; $RQ ${st#*|} --n $n --y-noise $sn ${spec#*|} --out $R/$t.csv"
        done
      done
    done
  done ;;
S)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --var-spike 0.03 --latent ratio --latent-noise fixed --latent-shared --p 200 --seeds $(seq -s ' ' 126 150)"
  for st in "lat|--generator latent" "equi|--generator equicorr" "dist|--generator distinct"; do
    for sn in 0 0.3 1; do
      for n in 100 400 1000; do
        t=S_cls_${st%%|*}_n${n}_s${sn}
        sub $t 1:00:00 "$HDR; $RQ --binarize ${st#*|} --n $n --y-noise $sn --out $R/$t.csv"
      done
      for n in 25 50 100 400 1000; do
        t=S_reg_${st%%|*}_n${n}_s${sn}
        sub $t 1:00:00 "$HDR; $RQ --y-std ${st#*|} --n $n --y-noise $sn --out $R/$t.csv"
      done
    done
  done ;;
V)
  RQ="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --var-spike 0.03 --latent ratio --latent-noise fixed --latent-shared --latent-noise-start oracle --y-std --p 200 --seeds $(seq -s ' ' 126 150)"
  for st in "lat|--generator latent" "equi|--generator equicorr" "dist|--generator distinct"; do
    for sn in 0.3 1; do
      for n in 100 400 1000; do
        t=V_reg_${st%%|*}_n${n}_s${sn}
        sub $t 1:00:00 "$HDR; $RQ ${st#*|} --n $n --y-noise $sn --out $R/$t.csv"
      done
    done
  done ;;
W)
  SEEDS=$(seq -s ' ' 151 175)
  RR="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --var-spike 0.03 --y-std --latent ratio --latent-noise fixed --seeds $SEEDS"
  RC="../.venv/bin/python diagnostics/prior_rq1.py --prior mc --var-spike 0.03 --binarize --seeds $SEEDS"
  # cells "n p noise-levels time": regression = N (n 100, p 200/1000/5000) + O (p 1000, n 50/200/500);
  # classification = P (n 100, p 200/1000/5000) + Q (p 200, n 400/1000)
  for st in "lat|--generator latent" "equi|--generator equicorr" "dist|--generator distinct"; do
    for task in reg cls; do
      if [ $task = reg ]; then
        CELLS=("100 200 0,0.3,1 2:00:00" "100 1000 0,0.3,1 6:00:00" "100 5000 0,0.3,1 16:00:00"
               "50 1000 0.3,1 3:00:00" "200 1000 0.3,1 3:00:00" "500 1000 0.3,1 3:00:00")
      else
        CELLS=("100 200 0,0.3,1 2:00:00" "100 1000 0,0.3,1 6:00:00" "100 5000 0,0.3,1 16:00:00"
               "400 200 0,0.3,1 2:00:00" "1000 200 0,0.3,1 2:00:00")
      fi
      for cell in "${CELLS[@]}"; do
        read n p sns tl <<< "$cell"
        for sn in ${sns//,/ }; do
          for arm in F3J F3Ens; do
            t=W_${task}_${st%%|*}_n${n}_p${p}_s${sn}_${arm}
            if [ $task = reg ]; then
              ex="$RR"; [ $arm = F3J ] && ex="$ex --latent-shared"
            else
              ex="$RC"
            fi
            sub $t $tl "$HDR; $ex ${st#*|} --n $n --p $p --y-noise $sn --arm $arm --out $R/$t.csv"
          done
        done
      done
    done
  done ;;
WR)
  [ -d $BASE/gemss/data/preprocessed_datasets ] || { echo "missing $BASE/gemss (git clone the gemss repo there)"; exit 1; }
  RP="../.venv/bin/python diagnostics/realdata_pairs.py --var-spike 0.03 --step-rule invL --seeds $(seq -s ' ' 1 20)"
  for dd in "diabetes 10" "diabetes 7" "preterm 10" "preterm 2" "arabidopsis 10"; do
    read ds dsz <<< "$dd"
    for arm in F3J F3Ens; do
      t=WR_${ds}_D${dsz}_$arm
      sub $t 8:00:00 "$HDR; $RP --dataset $ds --arm $arm -D $dsz --out $R/$t.csv"
    done
  done ;;
CC)
  [ -d $BASE/gemss/data/preprocessed_datasets ] || { echo "missing $BASE/gemss (git clone the gemss repo there)"; exit 1; }
  RC=$BASE/results/core_count; mkdir -p $RC
  CP="../.venv/bin/python diagnostics/core_padding.py count"
  for ds in diabetes preterm; do for pr in mc exact ss; do for sp in 0.01 0.03 0.1; do
    tl=2:00:00; [ $pr = exact ] && tl=4:00:00          # exact: ~1 min per fit locally at p 487
    t=CC_${ds}_real_${pr}_$sp
    sub $t $tl "$HDR; $CP --dataset $ds --prior $pr --var-spike $sp --labels real --seeds 1 2 3 4 5 --out $RC/$t.csv"
    t=CC_${ds}_semi_${pr}_$sp
    sub $t $tl "$HDR; $CP --dataset $ds --prior $pr --var-spike $sp --labels semi --seeds $(seq -s ' ' 1 10) --out $RC/$t.csv"
  done; done; done ;;
CS)
  [ -d $BASE/gemss/data/preprocessed_datasets ] || { echo "missing $BASE/gemss (git clone the gemss repo there)"; exit 1; }
  RC=$BASE/results/core_count; mkdir -p $RC
  CP="../.venv/bin/python diagnostics/core_padding.py count --prior mc --var-spike 0.03"
  for ds in diabetes preterm; do for c in 10 100; do
    tl=4:00:00; [ $c = 100 ] && tl=10:00:00            # 10 000 supports: ~4 min per fit locally
    t=CS_${ds}_real_sup$((100 * c))
    sub $t $tl "$HDR; $CP --dataset $ds --labels real --supports-coeff $c --seeds 1 2 3 4 5 --out $RC/$t.csv"
    t=CS_${ds}_semi_sup$((100 * c))
    sub $t $tl "$HDR; $CP --dataset $ds --labels semi --supports-coeff $c --seeds $(seq -s ' ' 1 10) --out $RC/$t.csv"
  done; done ;;
CE)
  [ -d $BASE/gemss/data/preprocessed_datasets ] || { echo "missing $BASE/gemss (git clone the gemss repo there)"; exit 1; }
  RC=$BASE/results/core_count; mkdir -p $RC
  CP="../.venv/bin/python diagnostics/core_padding.py count"
  for ds in diabetes preterm; do for cfg in "mc 0.03" "ss 0.03" "exact 0.03" "exact 0.01"; do
    read pr sp <<< "$cfg"
    tl=2:00:00; [ $pr = exact ] && tl=10:00:00
    for sl in 3 1; do
      t=CE_${ds}_real_${pr}_${sp}_slab$sl
      sub $t $tl "$HDR; $CP --dataset $ds --prior $pr --var-spike $sp --var-slab $sl --labels real --seeds 1 2 3 4 5 --out $RC/$t.csv"
      t=CE_${ds}_semi_${pr}_${sp}_slab$sl
      sub $t $tl "$HDR; $CP --dataset $ds --prior $pr --var-spike $sp --var-slab $sl --labels semi --seeds $(seq -s ' ' 1 10) --out $RC/$t.csv"
    done
  done; done ;;
CL)
  [ -d $BASE/gemss/data/preprocessed_datasets ] || { echo "missing $BASE/gemss (git clone the gemss repo there)"; exit 1; }
  RC=$BASE/results/core_count; mkdir -p $RC
  CP="../.venv/bin/python diagnostics/core_padding.py count --prior ssl --ssl-eps-rel 1.0"
  for ds in diabetes preterm; do for l0 in 47.1 141.4; do for l1 in 1 0.1; do
    t=CL_${ds}_real_l0${l0}_l1${l1}
    sub $t 2:00:00 "$HDR; $CP --dataset $ds --ssl-lam0 $l0 --ssl-lam1 $l1 --labels real --seeds 1 2 3 4 5 --out $RC/$t.csv"
    t=CL_${ds}_semi_l0${l0}_l1${l1}
    sub $t 2:00:00 "$HDR; $CP --dataset $ds --ssl-lam0 $l0 --ssl-lam1 $l1 --labels semi --seeds $(seq -s ' ' 1 10) --out $RC/$t.csv"
  done; done; done ;;
CW)
  [ -d $BASE/gemss/data/preprocessed_datasets ] || { echo "missing $BASE/gemss (git clone the gemss repo there)"; exit 1; }
  RC=$BASE/results/core_count; mkdir -p $RC
  CP="../.venv/bin/python diagnostics/core_padding.py count"
  for ds in diabetes preterm; do for lab in real semi; do
    [ $lab = real ] && SD="1 2 3 4 5" || SD="$(seq -s ' ' 1 10)"
    for cfg in "0.03 0.5" "0.03 2" "0.01 0.5" "0.01 1" "0.01 2"; do
      read sp sl <<< "$cfg"
      t=CW_${ds}_${lab}_ss_sp${sp}_slab$sl
      sub $t 2:00:00 "$HDR; $CP --dataset $ds --prior ss --var-spike $sp --var-slab $sl --labels $lab --seeds $SD --out $RC/$t.csv"
    done
    for l0 in 47.1 141.4; do for l1 in 0.5 2; do
      t=CW_${ds}_${lab}_ssl_l0${l0}_l1$l1
      sub $t 2:00:00 "$HDR; $CP --dataset $ds --prior ssl --ssl-eps-rel 1.0 --ssl-lam0 $l0 --ssl-lam1 $l1 --labels $lab --seeds $SD --out $RC/$t.csv"
    done; done
  done; done ;;
SH)
  [ -d $BASE/gemss/data/preprocessed_datasets ] || { echo "missing $BASE/gemss (git clone the gemss repo there)"; exit 1; }
  RC=$BASE/results/core_count; mkdir -p $RC
  CP="../.venv/bin/python diagnostics/core_padding.py count"
  SO="../.venv/bin/python diagnostics/shootout.py"
  RH="$HDR; . /etc/profile >/dev/null 2>&1; type module >/dev/null 2>&1 || . /opt/ohpc/admin/lmod/lmod/init/bash; \
export MODULEPATH=/opt/ohpc/pub/modulefiles; module load R/4.2.1-foss-2022a; export R_LIBS_USER=\$HOME/R/lib-4.2.1; \
command -v Rscript || exit 3; unset PYTHONPATH"
  for ds in diabetes preterm; do
    for lab in real semi semireg; do
      case $lab in real) SD="1 2 3 4 5" ;; *) SD="$(seq -s ' ' 1 10)" ;; esac
      for tau in 0.5 1; do
        t=SH_${ds}_${lab}_mom_tau$tau
        sub $t 2:00:00 "$HDR; $CP --dataset $ds --prior mom --var-spike 0.03 --mom-tau $tau --init-sd 0.01 --labels $lab --seeds $SD --out $RC/$t.csv"
      done
      for m in susie sparsevb; do
        t=SH_${ds}_${lab}_$m
        sub $t 2:00:00 "$RH; $SO --method $m --dataset $ds --labels $lab --seeds $SD --out $RC/$t.csv"
      done
      t=SH_${ds}_${lab}_l0
      sub $t 2:00:00 "$HDR; $SO --method l0 --dataset $ds --labels $lab --seeds $SD --out $RC/$t.csv"
    done
    SD="$(seq -s ' ' 1 10)"
    sub SH_${ds}_semireg_adopted 2:00:00 "$HDR; $CP --dataset $ds --prior adopted --var-spike 0.03 --labels semireg --seeds $SD --out $RC/SH_${ds}_semireg_adopted.csv"
    sub SH_${ds}_semireg_ss 2:00:00 "$HDR; $CP --dataset $ds --prior ss --var-spike 0.03 --var-slab 1 --labels semireg --seeds $SD --out $RC/SH_${ds}_semireg_ss.csv"
    for l1 in 1 2; do
      sub SH_${ds}_semireg_ssl_l1$l1 2:00:00 "$HDR; $CP --dataset $ds --prior ssl --ssl-eps-rel 1.0 --ssl-lam0 141.4 --ssl-lam1 $l1 --labels semireg --seeds $SD --out $RC/SH_${ds}_semireg_ssl_l1$l1.csv"
    done
    for sg in parity oracle; do
      sub SH_${ds}_semireg_amvi_$sg 4:00:00 "$HDR; $SO --method amvi --amvi-sigma $sg --dataset $ds --labels semireg --seeds $SD --out $RC/SH_${ds}_semireg_amvi_$sg.csv"
    done
  done ;;
XC)
  RC="../.venv/bin/python diagnostics/prior_rq1.py --binarize --seeds $(seq -s ' ' 151 175)"
  for st in "lat|--generator latent" "equi|--generator equicorr" "dist|--generator distinct"; do
    for cell in "100 200 2:00:00" "100 1000 6:00:00" "100 5000 16:00:00" "400 200 2:00:00" "1000 200 2:00:00"; do
      read n p tl <<< "$cell"
      for sn in 0 0.3 1; do
        for cfg in "mc_J|--prior mc --var-spike 0.03 --arm F3J" "ssl1_J|--prior ssl --ssl-lam0 141.4 --ssl-lam1 1 --arm F3J" \
                   "ssl1_E|--prior ssl --ssl-lam0 141.4 --ssl-lam1 1 --arm F3Ens" "ssl2_J|--prior ssl --ssl-lam0 141.4 --ssl-lam1 2 --arm F3J"; do
          t=XC_cls_${st%%|*}_n${n}_p${p}_s${sn}_${cfg%%|*}
          sub $t $tl "$HDR; $RC ${st#*|} --n $n --p $p --y-noise $sn ${cfg#*|} --out $R/$t.csv"
        done
      done
    done
  done ;;
*) echo "usage: submit_prior.sh T|1|T1|B|E|C|D|F|G|GB|H|I|J|K|L|M|N|O|P|Q|S|V|W|WR|CC|CS|CE|CL|CW|SH|XC"; exit 1 ;;
esac
echo "submitted: $(grep -vc FAILED $IDS)  failed: $(grep -c FAILED $IDS)"
