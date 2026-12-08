# Replication result — ray2020_spike-slab-vb-logistic

## Verdict: NOT REPRODUCED · INCONSISTENT

As published (eq. 12 with w fixed at a0/(a0 + b0) = ½, a0 = b0 = λ = 1), Table 1's VB (Lap) row is not reproduced by
our implementation or by the authors' own package. The row is matched (TPR, FDR, MSPE) only under an adaptive inclusion
prior (mean-field q(w), or the package's LASSO-based empirical Beta), while the paper's VB (Gauss) row matches only the
fixed prior. So the paper's own comparison of the two slabs mixes two priors.

## Claim by claim (as-published run: second run, converged, the reading more favourable to the method = sequential, `ours_seq`)

| Claim | Kind | Claimed 📄 | Ours ✅ | Tolerance | Result |
|---|---|---|---|---|---|
| C1 TPR, Test 0 | absolute | 1.00 ± 0.00 | 1.000 | ≥ 0.99 | pass |
| C2 FDR | absolute | 0.03 ± 0.10 | 0.846 ± 0.030 | ± 0.020 | **fail** |
| C3 ℓ2 | absolute | 0.57 ± 0.37 | 7.01 ± 1.25 | ± 0.19 | **fail** |
| C4 MSPE | absolute | 0.04 ± 0.02 | 0.275 ± 0.020 | ± 0.009 | **fail** |
| C5 VB (Gauss) FDR / ℓ2 / MSPE | absolute | 0.84 / 3.34 / 0.25 | 0.845 / 3.95 / 0.271 | ± 0.012 / 0.089 / 0.010 | pass / fail / fail |
| C6 ordering Lap < Gauss (FDR, ℓ2, MSPE) | ordering | Lap better on all three | Lap worse on ℓ2 and MSPE, FDR level | CI excluding 0 | **fail** |
| C7 Test 0 coverage / length, non-zero | absolute | 1.00 / 2.87 | 0.00 / 0.95 | bound / ± 0.027 | fail / fail |
| C7 Test 0 coverage / length, zero | absolute | 1.00 / 0.00 | 0.975 / 0.41 | bound / ≤ 0.005 | undecidable / fail |
| C8–C10 (Tests 1–3) | absolute | Table 2 | see `second_run_score.txt` | mean / bound / length rules | 3 pass (Test 1 non-zero coverage 0.79 vs 0.82; zero-coefficient coverage in Tests 1 and 2), the other 9 fail |

The other as-published readings are no better:
- `ours_jac`, Algorithm 1: 3 of 21 claims pass, and 38.5 % of Test 0 fits hit the 1 000-iteration cap;
- `ours_jac_new`, literal γ step: 4 of 21.

The authors' package with a0 = b0 = 1 (`pkg_lap`) passes 6 of 21, but its fits stop unconverged (its own stopping test,
audit) and it returns σ < 0 for 71 % of coordinates.

## With our change

**Mean-field q(w)** for w ~ Beta(1, 1), arm `ours_seq_qw`. It is a reading beyond the printed eq. (12):
`ASSUMPTIONS.md`, `PREDICTION_qw.md`.
- C1, C2 (FDR 0.022), C4 (MSPE 0.036) and the zero-coefficient columns of Table 2 (Tests 0–2) pass.
- C3 fails low: ℓ2 0.38, better than the paper's 0.57.
- The non-zero-coefficient intervals fail: Test 0 length 0.64 vs 2.87; Test 2 coverage 0.00 vs 0.94.
- C6 passes against the fixed-w Gaussian arm and fails against the q(w) Gaussian arm, which is just as sparse: FDR
  0.028.
- Outcome of this run: PARTLY REPRODUCED (10 of 21).

**The package's empirical Beta(ŝ, p − ŝ)** (diagnostic, `PREDICTION_empirical-prior.md`): FDR 0.020, ℓ2 0.377, MSPE
0.036 for the package and for ours, which agree to 0.004.

**The derived constant** (+½ log(π/2), `ours_seq_der`): no better than printed (3 of 21).

## Diagnosis

- **Our implementation deviates?**
  - Checked by the independent audit (`audit/AUDIT.md`, 2026-12-08). It found the core updates IDENTICAL or
    EQUIVALENT to eqs. (11)–(13), the interval routine correct by brute force, and four problems, all fixed for the
    second run: the package-copied stopping test, η at iteration 1, the literal γ step (added as a reading), and |σ|
    in intervals.
  - Code agreement with the package passes where the package's sign defect does not reach the selected coordinates
    (`PREDICTION_ca-empirical.md`: identical selections in 100 % of data sets). Under Beta(1, 1) it fails because the
    package lands on σ < 0 (`PREDICTION_sigma-sign.md`).
- **The paper depends on unreported conditions:**
  - its VB (Lap) row needs a sparse or adaptive inclusion prior (shown by the q(w) and empirical-prior runs), which
    neither the text (a0 = b0 = 1) nor eq. (12) (fixed log(b0/a0)) states;
  - the initialisation and the convergence rule are not stated.
- **The paper is inconsistent:**
  - (i) The update order: the p. 6–7 text describes sequential CAVI, Algorithm 1 parallel updates.
  - (ii) Eq. (12) omits ½ log(2/π) of the KL, which the authors' linear paper (Ray & Szabó 2022, eq. 17) contains, and
    so does the package.
  - (iii) The VB (Lap) and VB (Gauss) rows of Table 1 cannot come from one treatment of w.
  - (iv) ❓ The Table 2 lengths for non-zero coefficients (2.87 at Test 0) need γ_j < 0.95 on strong true signals,
    which no run here produced.
- Not settled: what produced the paper's ℓ2 (0.57, ours 0.38 under q(w)) and its interval lengths.

## Effort log

- **2026-12-06:**
  - paper added to the library and read (main text; the supplement is not in the proceedings PDF);
  - package source read;
  - profile accepted; `CLAIM.md` committed (`fad4ea9`) before any code;
  - implementation and first run (40 jobs).
- **2026-12-07:**
  - first scoring: NOT REPRODUCED, the package included;
  - diagnostics with predictions: empirical prior (confirmed) and σ sign (partly).
- **2026-12-08:**
  - code-agreement check under the empirical prior (pass);
  - independent audit;
  - fixes; second run (160 jobs) with converged readings and q(w); scoring.
- **Stopped here:** the comparison needs a correct implementation of the family and the condition under which it
  works, and both are established.
- **Next if more were needed:**
  - the paper's supplement (arXiv version), for its derivation and λ sensitivity;
  - asking the authors which prior produced Table 1 (an advisor decision);
  - the linear paper (Ray & Szabó 2022) for the regression arm.

## Tolerance or scoring changes

- **2026-12-07, before scoring the first run:** `score.py`'s outcome rule was aligned with `CLAIM.md`'s "Not
  reproduced if". A draft had required that no claim pass.
- **2026-12-08:** the scorer gained the second run's arm list and the Gaussian-partner choice. The rules themselves
  are unchanged. The first-run scores are kept in `first_run_score.txt`.

## What the paper does not say

**The condition under which the method works:** a sparse or adaptive inclusion prior.
- With w fixed at ½ on p > n logistic data (separable labels), the converged VB keeps about 12 false positives per
  run with large coefficients (ℓ2 ≈ 7).
- With mean-field q(w), or a LASSO-based empirical Beta, it selects the true support (FDR 0.02).
- Also unstated: the initialisation, the convergence rule, and which update order produced the table.

## Use as a baseline

"Our implementation of Ray, Szabó & Clara's spike-and-slab VB: as published NOT REPRODUCED · INCONSISTENT; with
mean-field q(w) (or the package's empirical prior) it reproduces Table 1's TPR, FDR and MSPE." Always state the
inclusion prior. The authors' package (`sparsevb` 0.1.1) returns σ < 0 and stops unconverged; if used, say so.

## Provenance

- commits: claims `fad4ea9`; first run `0978283`; diagnostics `5817d6e`, `2bad27d`; audit fixes and second run
  `9e515f6`.
- seeds: data set r of test t: `50056 + r + 9973·t`. Date: 2026-12-08.
- regenerate (RCI):

```bash
bash experiments/replication/ray2020_spike-slab-vb-logistic/submit_rep2.sh   # second run
python score.py ~/amvi_compare/results/replication/ray2020_run2 "REP2_*.csv"
```
