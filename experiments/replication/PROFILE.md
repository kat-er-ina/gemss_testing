# Replication profile — GEMSS comparison (gemss_testing)

This file **belongs to the project**. It was created from the `replicate` skill's template (2026-12-06) and is edited
here, never in the skill. Status: **PROPOSED, awaiting the user's acceptance** — no claim is written before that.

| # | Slot | This project |
|---|---|---|
| 1 | **System as published, and its convention** | The paper's simulated data: design matrix (distribution, n, p, scale σ of the entries), true coefficient vector θ0, labels from the paper's model (logistic: Bernoulli(Ψ(xᵀθ0)), no intercept; linear: Gaussian noise of the stated s.d.). Copy verbatim: n, p, the design law, θ0, the noise or link, the number of runs. **Conventions to check before any run:** (a) intercept or not; (b) X standardised or raw; (c) Laplace slab Lap(λ) density (λ/2)e^{−λ|θ|} (s.d. √2/λ) vs a scale parameter; (d) the Beta(a0, b0) hyperprior on the inclusion weight; (e) the selection rule behind TPR / FDR (γ_j > 0.5 or another threshold); (f) the posterior mean used for ℓ2 and MSPE (γ_j µ_j); (g) "±" = s.d. over runs or s.e. |
| 2 | **Scenario** | Per reported run: n, p, design law, θ0 (support, values), link / noise, runs (200 in the paper), seeds (ours: independent per run and per problem, rules §4). |
| 3 | **Method settings** | a0, b0, λ; slab family (Laplace / Gaussian); initialisation; update order (parallel as Algorithm 1, or prioritised as the package); convergence tolerance and iteration cap; for the package: `sparsevb` 0.1.1 on R 4.2.1 (RCI module R/4.2.1-foss-2022a; dependency RcppEnsmallen 0.2.22.1.1 from the CRAN archive, the newest that builds on R 4.2), the call and its defaults. For our implementation: commit, language, optimiser. |
| 4 | **Claim types and default tolerances** | Table below. Code-agreement claims (our implementation vs the authors' package on identical data) are a project-specific type: they test the implementation, not the paper. |
| 5 | **Ladder** | ① the authors' package on the paper's own setting (does the package reproduce the paper?) → ② our single-component implementation on the paper's setting, against the paper and the package → ③ our implementation on our data (the battery of COMPARISON_PLAN §50.43–§50.54: diabetes / preterm X, real and semi-synthetic labels) → ④ the mixture version inside GEMSS (option C), checked against exact enumeration at small p → ⑤ the full evaluation. One change per stage. |
| 6 | **Condition for the method to work** | The paper's design compatibility (eq. 8; roughly n ≳ s0² log p) and identifiability. Look for: separable labels with p > n (§50.54: on such data the point-mass references selected one feature with a coefficient > 5); λ outside the theory's range (the simulations use λ = 1, eq. 4 asks for λ ≥ 2‖X‖√log p). |
| 7 | **Run failures and safety** | Non-convergence, NaN / inf, R errors and timeouts are counted and reported as failed runs, never dropped. No hardware safety issues (simulation only). Compute on RCI via sbatch only (no computing on the login node). |
| 8 | **Minimum runs (stochastic methods)** | As in the paper (200 for Tables 1–2). Code-agreement claims: at least 50 datasets. Otherwise at least 25 (the project's usual seed count). |

## Default tolerances by claim type

| Claim type | Default (argued per claim in `CLAIM.md`) |
|---|---|
| mean over runs from a table (value ± s.d. over R runs) | our mean within 2 combined standard errors, √(s_paper²/R_paper + s_ours²/R_ours), of the paper's mean; three bands (pass / undecidable / fail) when the s.d. is 0.00 as printed (precision 0.005) |
| proportion near a bound (TPR = 1.00 ± 0.00, coverage 1.00) | pass if ours ≥ 0.99 (printing precision 0.005 plus Monte Carlo error), fail if < 0.97, undecidable between |
| ordering ("A beats B in every metric") | the same order on every metric the paper orders, each difference with our 95 % CI excluding 0 |
| run time | shape only (hardware unknown): the same order between methods |
| code agreement (ours vs the package, identical data) | inclusion probabilities: max |Δγ| ≤ 0.05 in ≥ 90 % of datasets; selected sets (γ > 0.5) identical in ≥ 90 %; posterior means of selected coordinates within 5 % relative in ≥ 90 %. Mismatches from different local optima are diagnosed by comparing the surrogate objective values |
