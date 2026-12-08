# Assumptions — ray2020_spike-slab-vb-logistic

Everything needed to run the replication that the paper does not state. Where the paper is ambiguous we choose in the
method's favour and list the alternatives (`rules.md` §2.2). Written 2026-12-06, before any code.

## Missing values we supplied

| # | Quantity | Paper says | We chose | Basis | Alternatives tried | Sensitivity of the claims |
|---|---|---|---|---|---|---|
| A1 | initial (µ, σ, γ) | `init_param()`, not stated | the package's start: µ = `cv.glmnet` ridge (alpha 0, `lambda.min`, no intercept), σ = 1, γ = ŝ/p with 1 on the features LASSO selects (`cv.glmnet` alpha 1, `lambda.1se`); computed in R once per data set and given to every run | the authors' own later choice; favours the method | none planned; CV fold randomness is fixed by the data set's seed | moderate (non-convex objective) |
| A2 | convergence rule, iteration cap | not stated | the package's: stop when the max change of the binary entropy of γ ≤ 1e−5, cap 1 000 iterations | the authors' own later choice | — | low |
| A3 | selection rule behind TPR / FDR | not stated | γ_j > 0.5 | the median-probability model, the usual reading | γ_j ≥ 0.5 (identical except at ties) | low |
| A4 | FDR when nothing is selected | not stated | 0 | the usual convention | — | low (TPR 1.00 means selections are non-empty) |
| A5 | the shortest 95 % interval of a spike-and-slab marginal | "intervals I_j, j = 1, …, p, of smallest length such that Q*(θ_j ∈ I_j) ≥ 0.95" | the shortest connected interval: {0} with length 0 if 1 − γ_j ≥ 0.95; otherwise the minimum length over intervals containing 0 and Gaussian intervals not containing 0, computed numerically; coverage = θ0,j ∈ I_j | the printed definition | — | moderate for C8–C10 coverage of non-zero coefficients |
| A6 | seeds | not stated | data set r of test t: numpy default_rng(base + r + 9973·t), base 50056; the R init uses set.seed of the same number | `rules.md` §4 | — | none (Monte Carlo only) |
| A7 | per-coordinate optimiser | L-BFGS (ensmallen in their C++) | scipy L-BFGS-B on the same 2-D objective with its analytic gradient, started at the previous (µ_j, σ_j), σ_j bounded below by 1e−8 | same algorithm family | Newton steps (not planned) | low (smooth 2-D problem) |
| A8 | VB (Gauss) updates | "the same variational family … standard normal" slabs | the package's Carbonetto–Stephens closed-form updates with slab s.d. 1 | the authors' own implementation of VB (Gauss) | — | low |

## Values fitted once (🔧)

None.

## Readings of ambiguous passages

| # | Passage (location) | Readings | Chosen | Why |
|---|---|---|---|---|
| R1 | "we also perform the parameter updates in parallel, updating the objective function parameter values only at the end of each iteration" (p. 7, Algorithm 1) | (a) Jacobi: every (µ_j, σ_j) minimised on one objective built from the iteration's start values, then all γ by (12); (b) sequential Gauss–Seidel as in the package (γ_j right after (µ_j, σ_j), the running prediction updated after each j, η once per sweep) | **(a) is the as-published run**; (b) is run too (it is also the CA1 reading) | (a) is what the text says; (b) is what the authors' package does; both are reported, the verdict refers to (a) |
| R2 | the constant in eq. (12) | (a) as printed: logit γ_j = log(a0/b0) + log(λσ_j) + ½ − (the (11)-type objective); (b) with + log√(π/2) from the full KL (= Ray & Szabó 2022, eq. 17) | **(a) as published**; (b) is the "with our change" run | the paper's printed equation first |
| R3 | update order in reading R1(b) | the package's: indices sorted by \|initial µ\|, decreasing | that | the package |

## Deliberate departures from the paper

Run only as "with our change", reported beside the as-published run:
- D1: the derived constant in eq. (12) (R2(b)).
- D2 (package-matching reading only): no feature-0 skip (the package's `if (j > 0)` is treated as a bug; CA1 mimics it,
  a separate CA1 run removes it).

## Changes after the first run

- **2026-12-06, before any replication run (only a local smoke test from a zero start, without the R start, had been
  seen: fits stopped after about 10 iterations, FDR about 0.7 from that start).**
  - Alternative reading added for A2: **entropy-only stopping** (arm `ours_jac_ent`), without the package's "bound rose
    after 5 iterations" test.
  - Reason: the package's bound expression looks ELBO-like except that its likelihood term has the sign of
    log(1 + e^{−η}) flipped (the Jaakkola–Jordan bound has −log(1 + e^{−η}) − η/2). Whether "rises" means "improves"
    is therefore unclear, and the test may stop fits early.
  - The as-published arm keeps A2 as written. Which reading favours the method is decided by the runs, and both are
    reported.
- **2026-12-06, package detail (source reading, before any run).** `svb.fit` passes a user-supplied `update_order`
  unchanged to C++, which indexes from 0, while its documentation says "a permutation of 1:ncol(X)". We pass the
  0-based order, as its own default path does.
- **2026-12-08, after the first run and the independent audit (`audit/AUDIT.md`).**
  - **What was known:**
    - the first run's scores (`first_run_score.txt`): every arm fails C2–C4, the package included;
    - the diagnostics: the empirical prior reproduces FDR and MSPE; the package returns σ < 0; CA passes under the
      empirical prior;
    - the audit.
  - **Changes**, for a **second run**; the first-run scores stay on record:
    - **A2 changed:** stopping by the entropy rule only. The package's bound-rise test stops unconverged fits: its
      bound has the sign of the log1p(e^{−η}) term flipped and lacks µ in the erf term, as in the package's C++.
    - **η from the initial values before the first update** in the as-published readings (Algorithm 1 and the
      p. 6–7 text); the first run used η = 1 as the package does.
    - **R1 revised:** the paper is internally inconsistent, since the p. 6–7 text describes sequential CAVI and
      Algorithm 1 parallel updates. Both are as-published readings, and the verdict takes the one more favourable to
      the method (rules §2.2).
    - **New reading R4:** the Jacobi γ cross term literally after the loop, with new µ_k (`ours_jac_new`), besides the
      iteration's objective (`ours_jac`).
    - **Metric fix:** the credible intervals use |σ|. The package returns σ < 0, so the first run's package-arm
      interval numbers (C7–C10 for `pkg_*`) were wrong; ours were unaffected.
    - **Diagnostic reading:** mean-field q(w) for the Beta(a0, b0) hyperprior (`*_qw`), a reading beyond the printed
      eq. (12) (`PREDICTION_qw.md`).
  - The claims and tolerances are unchanged.

