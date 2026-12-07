# Prediction — sigma-sign (diagnostic run, written 2026-12-07 before the run)

**Known when written:**
- CA1 fails: our package-matching arm and the package differ in γ by a median 0.57 on 50 data sets, never with the same
  selection, while our Gaussian-slab arm reproduces the package's Gaussian results exactly.
- From the source: the package's per-coordinate L-BFGS (ensmallen) optimises (µ_j, σ_j) **without a positivity
  constraint** (`sigma(j) = x(1)`, the `abs` commented out), with −log|σ|.
- For σ < 0 the slab terms reverse sign: f(µ, −t) = f(µ, t) − 2λE_t|θ|. So a negative σ lowers the objective, rewards
  large |µ| and raises γ (logit = const − f_min).
- Our implementation bounds σ ≥ 1e−8.

**Idea.** The Laplace-slab disagreement (CA1), and part of the package's high FDR, come from σ_j < 0 solutions in the
package.

**Run.** Test 0, data sets 0–49.
- The package's returned σ: share of coordinates with σ_j < 0, overall and among γ_j > 0.5.
- Ours in the package-matching reading with σ unconstrained (the package's objective with log|σ|, scipy L-BFGS without
  bounds, start σ = 1).
- CA1 against the package as before.

**Expected:**
- the package returns σ_j < 0 for ≥ 10 % of the coordinates it selects;
- ours with σ unconstrained agrees with the package much better: median max |Δγ| < 0.1, identical selections in
  ≥ 50 % of data sets.

**Why:** with σ free, both optimisers can cross σ = 0 in one line-search step, where the barrier −log|σ| is infinitely
thin, and then settle on the lower negative-σ branch. With the same objective they should then land in the same places.

**Proves the idea wrong:** the package's σ are all ≥ 0. A sign problem would then not be the cause of the CA1 mismatch.
Also: if σ < 0 occurs but ours-unconstrained still disagrees (median max |Δγ| > 0.3), the sign is not the whole story.

## Outcome (appended after the run; the prediction above is not edited)
