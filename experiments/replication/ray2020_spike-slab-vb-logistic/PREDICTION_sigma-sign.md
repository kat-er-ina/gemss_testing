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

**2026-12-08.** Runs: as above (50 data sets for the unconstrained arm).

- **Result:**
  - ✅ The package returns σ_j < 0 for 70.8 % of all coordinates and **61.7 % of the coordinates it selects** under
    Beta(1, 1).
  - ✅ Under the empirical prior: 76.5 % of all coordinates, but **0 %** of the selected ones; the negative σ fall only on
    excluded coordinates, γ ≈ 0.
  - ✅ Our unconstrained arm (`ours_free`: the package's objective with log|σ|, scipy L-BFGS-B without bounds) **never**
    reaches σ < 0 (0 %). CA against the package still fails: median max |Δγ| 0.573, identical selections in 0 % of
    data sets.
- **Matches the prediction?** Partly.
  - The first part holds: σ < 0 in ≥ 10 % of selected coordinates.
  - The second part fails, and the stated falsifier "σ < 0 occurs but ours-unconstrained still disagrees" is met.
  - With the same objective, our optimiser stays on the σ > 0 branch, while the package's ensmallen L-BFGS crosses
    σ = 0. The −log|σ| barrier is a single point, which one line-search step can jump.
- **What follows:**
  - ❓ The CA1 mismatch and the package's extra inclusions under Beta(1, 1) come from its optimiser landing on the
    negative-σ branch, where the slab term enters with the opposite sign: f(µ, −t) = f(µ, t) − 2λE_t|θ|. That is not the
    KL objective, which requires σ > 0. We record it as a defect of the package, not of the method.
  - Under the empirical prior the negative σ fall only on excluded coordinates, and the package and ours agree on
    average (table in `PREDICTION_empirical-prior.md`).
  - A per-data-set CA check under the empirical prior is the next diagnostic (`PREDICTION_ca-empirical.md`).
