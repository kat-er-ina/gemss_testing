# Prediction — qw (second run, written 2026-12-08 before the run)

- **What this run tests:** the audit's side hypothesis. The paper's prior (eq. 9) has w ~ Beta(a0, b0), but its
  eq. (12) fixes w at the prior mean. A standard mean-field factor q(w) = Beta(a0 + Σγ, b0 + p − Σγ) replaces log(a0/b0)
  in the γ logit by ψ(a0 + Σγ) − ψ(b0 + p − Σγ), an inclusion prior that adapts to the number selected.
- **Change from the converged run (one thing):** the treatment of w (`w_mode='vb'`), with a0 = b0 = 1. Arms:
  `ours_seq_qw`, `ours_jac_qw`, `ours_gauss_qw`.
- **Expected:**
  - Test 0, Laplace slab: TPR 1.00, FDR ≤ 0.05, MSPE within the C4 tolerance of 0.04, ℓ2 **below** 0.57 (about 0.3).
    So C1, C2 and C4 pass and C3 fails low, as for the empirical prior.
  - Table 2 lengths for non-zero coefficients are not reproduced: about 0.6 against 2.87 on Test 0. Test 2 is shrunk
    heavily, with coverage near 0 (the audit's 2 data sets).
  - The Gaussian slab with q(w) also gives a low FDR (≤ 0.1), far from the paper's VB (Gauss) FDR 0.84.
- **Why:**
  - With Σγ ≈ 2 and p = 500, ψ(3) − ψ(499) ≈ −5.3, about the sparsity of the package's empirical prior, which matched
    FDR and MSPE.
  - The Gaussian-slab VB under the same adaptive prior has no reason to keep about 10 false positives.
- **What the outcome would mean:** if the q(w) Laplace arm reproduces the VB (Lap) row while the fixed-w Gaussian arm
  reproduces the VB (Gauss) row, but the q(w) Gaussian arm does not, the paper's two rows were produced under different
  treatments of the inclusion prior. The source would then be INCONSISTENT for C6 (the Lap-vs-Gauss comparison).
- **This would prove the idea wrong:** Test 0 FDR > 0.2 for `ours_seq_qw`. Mean-field q(w) would then not explain the
  paper's VB (Lap) row.

---

## Outcome

**2026-12-08.** Second run as above.

- **Result:** ✅
  - Mean-field q(w), a0 = b0 = 1, Test 0, `ours_seq_qw` (the Jacobi version is the same within 0.01):
    TPR 1.00, FDR 0.022 ± 0.093, ℓ2 0.380 ± 0.252, MSPE 0.036 ± 0.026.
    - C1, C2, C4 pass; C3 fails **low** (better than the paper's 0.57 ± 0.37).
  - Table 2:
    - zero-coefficient columns pass on Tests 0–2 (coverage 1.00, length 0.000–0.004);
    - non-zero-coefficient columns fail: Test 0 length 0.64 vs 2.87, coverage 0.75 vs 1.00; Test 2 coverage 0.00 vs
      0.94, length 0.43 vs 2.27, heavy shrinkage as in the audit;
    - Test 3 fails throughout.
  - Gaussian slab with q(w) (`ours_gauss_qw`): FDR 0.028, ℓ2 0.38, MSPE 0.037, far from the paper's VB (Gauss) row
    (0.84, 3.34, 0.25).
  - The fixed-w Gaussian arm reproduces that row's FDR (0.845 vs 0.84); its ℓ2 is 3.95 vs 3.34, outside tolerance.
  - C6 (Lap < Gauss on FDR, ℓ2, MSPE): passes against the fixed-w Gaussian arm, fails against the q(w) Gaussian arm
    (the differences are ≈ 0).
- **Matches the prediction?** Yes, on every expected point:
  - Test 0 FDR ≤ 0.05;
  - MSPE within tolerance;
  - ℓ2 below 0.57;
  - non-zero Table 2 lengths not reproduced;
  - Test 2 shrunk;
  - Gaussian q(w) FDR ≤ 0.1.
- **What follows:**
  - ❓ The paper's VB (Lap) row is consistent with an adaptive (or empirically sparse) inclusion prior. Its VB (Gauss)
    row is consistent only with w fixed at ½. The two rows cannot come from one treatment of w, so C6 compares methods
    run under different priors. The source is INCONSISTENT for C6.
  - ❓ (ours, arithmetic) The Table 2 lengths for non-zero coefficients (e.g. 2.87 at Test 0 with coverage 1.00) are
    what an interval containing 0 gives, [0, µ + 1.6σ] with µ ≈ 2.6. That requires γ_j < 0.95 on the true signals. Our
    fits put γ_j ≈ 1 there, so their intervals are central, length ≈ 4σ ≈ 0.6. What made the paper's γ_j < 0.95 on
    strong signals is not explained.
