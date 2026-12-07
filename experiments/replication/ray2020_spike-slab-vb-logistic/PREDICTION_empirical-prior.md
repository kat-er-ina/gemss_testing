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
