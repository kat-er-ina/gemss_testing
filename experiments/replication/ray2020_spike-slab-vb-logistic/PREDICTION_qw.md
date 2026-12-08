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
