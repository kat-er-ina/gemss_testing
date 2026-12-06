# Replication claims — ray2020_spike-slab-vb-logistic

> Written **before** any implementation or run, and committed (2026-12-06). Rules: `replicate` skill, `rules.md`.
> Profile: `../PROFILE.md` (accepted by the user 2026-12-06).

## Reference

- K. Ray, B. Szabó, G. Clara, "Spike and slab variational Bayes for high dimensional logistic regression", Advances in
  Neural Information Processing Systems 33, pp. 14423–14434, 2020. No DOI; arXiv 2010.11665.
- Citation verified: NeurIPS proceedings page and its BibTeX (papers.nips.cc, hash a5bad363fc47f424ddf5091c8471480a)
  and the arXiv API, 2026-12-06. DBLP refused automated access.
- Paper: `~/agents/library/ray2020_spike-slab-vb-logistic.pdf` (proceedings PDF, main text only; the supplement with
  the derivation, Section 11, and the extra simulations, Sections 8.2–8.3, is not in it and was not read); note
  `~/agents/library/ray2020_spike-slab-vb-logistic.md`.
- Reference implementation: the authors' R package `sparsevb` 0.1.1 (CRAN, GPL-3), installed on RCI. Its source was
  read (`fit_logit.cpp`, `laplace_obj_fn.cpp`, `svb.fit`); nothing is copied into our code.

## Method under replication

Mean-field spike-and-slab variational Bayes for logistic regression without intercept.
- Prior: θ_j ~iid (1 − w) δ0 + w Lap(λ), Lap density (λ/2)e^{−λ|θ|}, w ~ Beta(a0, b0) (eq. 9, p. 6).
- Variational family: ∏_j [γ_j N(µ_j, σ_j²) + (1 − γ_j) δ0] (eq. 5, p. 4). It learns per coefficient an inclusion
  probability γ_j and a Gaussian slab (µ_j, σ_j): coefficients are exactly zero with probability 1 − γ_j.
- Objective: the KL is replaced by the Jaakkola–Jordan-type upper bound (10) with a free η ∈ Rⁿ.
- Coordinate ascent:
  - (µ_j, σ_j) minimise the closed-form objective (11) (p. 7) by L-BFGS;
  - γ_j follows the logit equation (12);
  - η_i² = E(x_iᵀθ)² (13).
- This is the single-component member of option C (COMPARISON_PLAN §50.46, §50.54). The mixture version inside GEMSS is
  ladder stage ④ and is not part of this replication.

## System as published

| field | value | location |
|---|---|---|
| design | X ∈ R^{n×p}, X_ij ~iid N(0, σ²), not standardised | p. 8 (Table 1 text), Table 2 caption p. 9 |
| n, p | 250, 500 | p. 8; Table 2 caption |
| model | logistic, P(Y = 1 \| x) = Ψ(xᵀθ0), **no intercept** | eq. 1, p. 1 |
| Test 0 (Table 1 and Table 2) | σ = 1, s = 2, θ0 = (2, 2, 0, …, 0) | p. 8; Table 2 caption |
| Test 1 | σ = 0.25, s = 5, θ0,1:s = 4 | Table 2 caption, p. 9 |
| Test 2 | σ = 2, s = 10, θ0,1:s = 6 | Table 2 caption |
| Test 3 | σ = 0.5, s = 15, θ0,1:s ~iid Unif(−2, 2) | Table 2 caption |
| runs | 200 per experiment | p. 8, p. 9 |

## Scenario as published

One fit per simulated data set; 200 data sets per experiment. Metrics (p. 8):
- TPR and FDR of the selected model;
- ℓ2 error of the posterior mean, ‖θ̂ − θ0‖₂;
- MSPE = ((1/n) Σ_i |Ψ(x_iᵀθ̂) − Ψ(x_iᵀθ0)|²)^{1/2} (the printed formula is a root mean square);
- run time;
- (Table 2) coverage and length of the 95 % marginal credible intervals I_j "of smallest length such that
  Q*(θ_j ∈ I_j) ≥ 0.95", separately for zero and non-zero coefficients.

## Method settings as published

- a0 = b0 = λ = 1 (p. 7).
- Laplace slab for VB (Lap). VB (Gauss) = "the same variational family (5) … but the Laplace slabs are replaced by
  standard normal distributions in the prior (9)" (p. 7).
- Algorithm 1 (p. 7): per iteration, η by (13), then (µ_j, σ_j) for every j by L-BFGS on (11), then γ by (12), with the
  updates performed "in parallel, updating the objective function parameter values only at the end of each iteration".
- Initialisation (`init_param()`), convergence criterion and iteration cap: **not stated** → `ASSUMPTIONS.md`.

## Checks before coding (`rules.md` §3)

- **Paper's own arithmetic.**
  - Table 1 is internally consistent. With TPR 1.00 and s = 2, FDR 0.03 means about 0.06 false positives per run for
    VB (Lap); FDR 0.84 means about 10.5 for VB (Gauss).
  - **Eq. (12)'s constant differs from a derivation and from the authors' own linear paper.**
    - KL(N(µ, σ²) ‖ Lap(λ)) = λE|θ| − log(λσ) − ½ − log√(π/2) gives log√(π/2) ≈ 0.226.
    - Ray & Szabó (JASA 2022) eq. 17 contains it: log(√π σλ / √2).
    - The NeurIPS eq. (12) and the package (`const_lodds = log α − log β + log λ + 0.5`) omit it, so their γ
      log-odds are lower by 0.226 for every coordinate.
    - As published = the printed eq. (12). The derived constant is a "with our change" run.
    - Sensitivity: γ near 0.5 only; low for the Table 1 claims.
- **Convention traps** (and what each convention would give):
  - (a) No intercept (model 1; package default `intercept = FALSE`).
  - (b) X raw N(0, σ²). The package recommends columns of norm √n, but does not rescale. Standardising X would change
    the effective λ by the factor σ, which matters most for Tests 1–3 (σ ≠ 1).
  - (c) λ is a rate, (λ/2)e^{−λ|θ|} (eq. 2), and the package's `prior_scale` is that rate. A scale reading (λ → 1/λ)
    would be identical at λ = 1.
  - (d) Beta(a0, b0) = Beta(1, 1). The package's default (alpha = ŝ, beta = p − ŝ from LASSO) differs and must be
    overridden.
  - (e) TPR / FDR selection rule not stated: γ_j > 0.5 (A3).
  - (f) θ̂ = the VB posterior mean, γ_j µ_j (implied by "posterior mean").
  - (g) "±" = standard deviation over the 200 runs ("we … report the means and standard deviations", p. 8).
- **Does the paper measure what it scores against?** Yes: θ0 is the simulated truth.
- **Reference implementation vs paper** (from reading the source; to be confirmed by runs):
  - The package updates **sequentially** (Gauss–Seidel), in a data-driven order (|ridge µ| decreasing), with γ_j right
    after (µ_j, σ_j), not "in parallel" as Algorithm 1.
  - Its γ update is skipped for the coordinate with index 0 (`if (j > 0)`), so γ_1 stays at its initial value.
  - Its convergence test is the max change in binary entropy of γ ≤ 1e−5, or a rise of its bound after 5 iterations;
    the cap is 1 000 iterations.

## Claims to reproduce

Tolerance rule for means over runs (profile): |ours − paper| ≤ 2√(s_paper²/200 + s_ours²/R_ours) + 0.005, the last term
being half the printed unit. Bound rule for proportions printed 1.00 ± 0.00: pass if ours ≥ 0.99, undecidable in
[0.97, 0.99), fail below 0.97. Lengths printed 0.00 ± 0.00: pass ≤ 0.005, undecidable ≤ 0.01, fail above.

### C1–C4 — VB (Lap), Table 1, p. 8 (table values, Test 0, 200 runs)
- **C1 TPR** = 1.00 ± 0.00 — bound rule.
- **C2 FDR** = 0.03 ± 0.10 — mean rule (≈ ±0.025 with s_ours ≈ 0.10).
- **C3 ℓ2-error** = 0.57 ± 0.37 — mean rule (≈ ±0.079).
- **C4 MSPE** = 0.04 ± 0.02 — mean rule (≈ ±0.009).
- Kind: absolute. Why: the paper's own scatter over 200 runs plus the printing precision.

### C5 — VB (Gauss), Table 1, p. 8 (table values, Test 0)
- TPR 1.00 ± 0.00 (bound rule); FDR 0.84 ± 0.04, ℓ2 3.34 ± 0.46, MSPE 0.25 ± 0.03 (mean rule).
- Kind: absolute.

### C6 — ordering, Table 1 and text p. 8
- "using Laplace slabs … generally outperforms the commonly used Gaussian slabs in all statistical metrics (ℓ2-loss,
  MPSE, FDR)".
- Pass if VB (Lap) < VB (Gauss) on FDR, ℓ2 and MSPE, each paired difference over the same 200 data sets with our 95 % CI
  excluding 0.
- Kind: ordering.

### C7–C10 — Table 2, p. 9 (table values; 200 runs; 95 % marginal credible intervals, shortest interval with mass ≥ 0.95)

| claim | test | coverage, non-zero | length, non-zero | coverage, zero | length, zero |
|---|---|---|---|---|---|
| C7 | Test 0 | 1.00 ± 0.00 (bound) | 2.87 ± 0.14 (mean) | 1.00 ± 0.00 (bound) | 0.00 ± 0.00 (length bands) |
| C8 | Test 1 | 0.82 ± 0.19 (mean) | 2.56 ± 0.20 (mean) | 1.00 ± 0.00 (bound) | 0.01 ± 0.01 (mean) |
| C9 | Test 2 | 0.94 ± 0.11 (mean) | 2.27 ± 0.16 (mean) | 1.00 ± 0.00 (bound) | 0.00 ± 0.00 (length bands) |
| C10 | Test 3 | 0.38 ± 0.12 (mean) | 1.33 ± 0.32 (mean) | 0.99 ± 0.01 (mean) | 0.03 ± 0.01 (mean) |

- Each cell is scored separately. Kind: absolute.

### CA1 — code agreement with the authors' package (project-specific claim type; ladder stage ②)
- Our implementation, in the package-matching reading (sequential, the package's order, its feature-0 skip mimicked,
  printed constant), against `sparsevb` on identical inputs: X, Y, a0 = b0 = λ = 1, and the same initial µ, σ, γ and
  update order, passed explicitly.
- Data: 50 data sets of Test 0.
- Pass if, in ≥ 90 % of data sets:
  - max_j |Δγ_j| ≤ 0.05;
  - the selected sets (γ > 0.5) are identical;
  - µ of the selected coordinates agree within 5 % relative.
- Mismatches are diagnosed by comparing the surrogate objective values: a different local optimum, or a wrong update.

## Not reproduced if

For our implementation, as published (Algorithm 1 as printed, with the assumptions of `ASSUMPTIONS.md`):
- C2, C3 and C4 are all outside their tolerances; **or**
- the ordering C6 fails on FDR or on ℓ2.

The same statement is applied to the authors' package run (ladder ①), whose verdict is reported separately. CA1 is
scored on its own: a CA1 fail means our implementation does not compute what the package computes, and stage ③ waits
for the diagnosis.

## Where we expect trouble

- **Initialisation, convergence rule and iteration cap are unstated.** The objective "is highly non-convex" (p. 7), so
  results may depend on the start. We use the package's start (A1), the authors' own later choice.
- **Parallel vs sequential updates.** Algorithm 1 says parallel; the package is sequential. Parallel coordinate
  updates in a correlated problem may oscillate. If the as-published reading fails where the sequential one passes,
  that is a finding about the paper's description.
- **The constant in eq. (12)** (above): as published vs derived.
- **The package's feature-0 skip** affects agreement on any data set whose first feature matters (in Test 0, feature 1
  is a true signal).
- **The supplement was not read** (derivation Section 11, the f of eq. 30, λ sensitivity 8.3). Gaps are filled from the
  main text and the package source.
- **Tests 1–3 depend on σ** through the unstandardised X; claim C8–C10 tolerances assume the design as printed.
- **Run time is not scored** (hardware unknown); reported only.
