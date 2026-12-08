# Prediction — empirical-prior (diagnostic run, written 2026-12-07 before the run)

**Known when written:** the replication runs (Tests 0–3, 200 data sets) are scored (`score.py`). Every arm fails C2–C4.
The authors' package itself, with a0 = b0 = λ = 1, gives FDR 0.83, ℓ2 1.87, MSPE 0.24 on Test 0, against the paper's
0.03, 0.57 and 0.04. The Gaussian-slab rows reproduce (FDR 0.83 vs 0.84). Under a0 = b0 = 1 the prior inclusion
probability is 0.5.

**Idea.** The paper's VB (Lap) row was produced with a strongly sparse inclusion prior, not the stated Beta(1, 1): for
example the package's default Beta(ŝ, p − ŝ) from LASSO, prior inclusion ≈ ŝ/p ≈ 0.004–0.02.

**Run.** Test 0, the same 200 data sets and starts.
- The package with its default alpha = ŝ, beta = p − ŝ (λ = 1).
- Ours (as published, Jacobi; and sequential) with a0 = ŝ, b0 = p − ŝ from the same LASSO fit.

**Expected:** FDR ≤ 0.10, ℓ2 ≤ 0.9, MSPE ≤ 0.07 for the package; ours similar.

**Why:** a sparse inclusion prior adds about log((p − ŝ)/ŝ) ≈ 4–6 nats against every inclusion. That removes the weak
false positives that the Beta(1, 1) prior admits, without touching the two strong true signals (θ = 2, n = 250).

**Proves the idea wrong:** FDR > 0.3 for the package under the empirical prior. The stated prior would then not be the
cause of the gap.

## Outcome (appended after the run; the prediction above is not edited)

**2026-12-08.** Runs: 10 RCI jobs, 200 Test 0 data sets (code `5817d6e`, `diag_rep.py`). ŝ: median 3, range 2–58.

| arm | FDR | ℓ2 | MSPE | selected |
|---|---|---|---|---|
| paper, VB (Lap) 📄 | 0.03 ± 0.10 | 0.57 ± 0.37 | 0.04 ± 0.02 | — |
| package, empirical Beta(ŝ, p − ŝ) ✅ | 0.020 ± 0.084 | 0.377 ± 0.230 | 0.036 ± 0.024 | 2.07 |
| ours as published (Jacobi), same prior ✅ | 0.022 ± 0.086 | 0.373 ± 0.224 | 0.036 ± 0.024 | 2.07 |
| ours sequential, same prior ✅ | 0.022 ± 0.086 | 0.374 ± 0.225 | 0.036 ± 0.024 | 2.07 |
| package, the stated Beta(1, 1) (replication run) ✅ | 0.829 ± 0.049 | 1.870 ± 0.277 | 0.237 ± 0.020 | 12.5 |

- **Matches the prediction?** Yes: FDR ≤ 0.10, ℓ2 ≤ 0.9, MSPE ≤ 0.07, for the package and for ours.
- Under the claims' tolerances FDR and MSPE would pass. ℓ2 is **lower** than the paper's, by 0.20, outside ±0.07.
- Ours, Jacobi or sequential, and the package agree to within 0.004 on every mean.
- **What follows:**
  - ❓ The paper's VB (Lap) row is consistent with a strongly sparse inclusion prior such as the package's default, not
    with the stated a0 = b0 = 1; under the stated prior both implementations give FDR 0.73–0.83.
  - The paper's VB (Gauss) row does reproduce under a0 = b0 = 1 (FDR 0.83 vs 0.84). That is consistent with the two rows
    having been run under different priors, but it does not prove it.
  - The ℓ2 gap (ours better) is not explained: possibly the paper's unstated start or iteration count for its own
    Algorithm 1 code. Untested.
