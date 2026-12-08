# Audit: paper vs. code — Ray, Szabó & Clara (NeurIPS 2020), spike-and-slab VB for logistic regression

- **Auditor:** independent agent (did not see CLAIM.md, ASSUMPTIONS.md, PREDICTION_*.md or any results)
- **Date:** 2026-12-08
- **Files examined:**
  - Paper: `~/agents/library/ray2020_spike-slab-vb-logistic.txt` and `.pdf` (pp. 6–9 rendered and read from the images: eqs. (9)–(13), Algorithm 1, Table 1, Table 2). Main text only; the supplement (Section 11 derivation) is not available.
  - Code: `svb_logistic.py` (method), `run_rep.py` (data, metrics, intervals; the embedded R script was read only to see what it calls).
- **Checks run** (scripts in the session scratchpad `audit_work/`, not in this repo; they import the two files and modify nothing):
  1. Finite-difference check of the gradient in `lap_obj`.
  2. Numerical quadrature of KL(N(μ,σ²) ‖ Lap(λ)), to check the constant in eq. (12).
  3. A correctly derived Jaakkola–Jordan ELBO, run next to the code's `bound()` along the code's own iterations.
  4. The effect of the first-iteration η.
  5. A brute-force check of `shortest_interval`.
  6. A side check of the w hyperprior (beyond the paper; see the last section).

Notation used below: h_i = tanh(η_i/2)/(4η_i), m = γ∘μ, r_ij = Σ_{k≠j} γ_k x_ik μ_k, yx_j = Σ_i (y_i − ½) x_ij.

## Derivation used as reference

With the JJ bound, log Ψ(t) ≥ log Ψ(η) + (t − η)/2 − h(η)(t² − η²). Then y·t − log(1 + e^t) ≥ (y − ½)t − h(η)t² + [log Ψ(η) − η/2 + h(η)η²].

For coordinate j (others fixed, divided by γ_j), the negative surrogate ELBO is

F_j(μ,σ) = λ E|θ| − log σ + c_sq (μ² + σ²) + c_lin μ + const, where

- E|θ| = σ√(2/π) e^{−μ²/2σ²} + μ erf(μ/√2σ),
- c_sq = Σ_i h_i x_ij²,
- c_lin = 2 Σ_i h_i x_ij r_ij − yx_j.

The exact KL is KL(N(μ,σ²) ‖ Lap(λ)) = λE|θ| − log(λσ) + ½ log(2/π) − ½; quadrature agrees to 1e-6. Setting ∂/∂γ_j = 0 with prior odds a0/b0 gives

logit γ_j = log(a0/b0) + log λ + ½ − ½ log(2/π) − F_j(μ_j, σ_j).

Optimising over η gives η_i² = E(x_iᵀθ)², which is eq. (13).

## Item-by-item comparison

| item | paper (location) | code | label | note |
|---|---|---|---|---|
| Model / likelihood | eq. (1), p. 1: P(Y=1\|x) = Ψ(xᵀθ), no intercept | `make_data`: `Y = (rng.random(N) < 1/(1+exp(-(X@th))))`; the method uses `yx = (Y - 0.5) @ X`; no intercept anywhere | IDENTICAL | |
| Prior: slab | eq. (9), p. 6; Lap(λ) density (λ/2)e^{−λ\|θ\|}, p. 3 | the Laplace terms enter through `lap_obj` (λE\|θ\|) and `log lam` in `lodds` | IDENTICAL | |
| Prior: hyperprior w ~ Beta(a0,b0) | eq. (9), p. 6; enters eq. (12) only as log(b0/a0), p. 7 | `lodds = log(a0) - log(b0)`; `bound()` uses w = a0/(a0+b0) | IDENTICAL (to eq. 12 as printed) | Neither the paper's eq. (12) nor the code has a variational factor for w. They use the fixed prior odds a0/b0, i.e. w is fixed at its prior mean, ½ for a0 = b0 = 1. A standard mean-field q(w) would give ψ(a0+Σγ) − ψ(b0+p−Σγ) instead. The code follows the printed paper. See the side observation below. |
| Variational family | eq. (5), p. 4: ∏ γ_j N(µ_j,σ_j²) + (1−γ_j)δ0, σ_j² > 0 | (μ, σ, γ) per coordinate; σ is the s.d., kept ≥ 1e-8 by the L-BFGS-B bound | IDENTICAL; σ ≥ 1e-8 is NOT IN THE PAPER | The bound is harmless. `sigma_free=True` (diagnostic, never used by `run_rep`) drops it. |
| JJ coefficient | eq. (11)/(12): (1/(4η_i)) tanh(η_i/2) | `h = 0.25*np.tanh(0.5*eta)/eta` | IDENTICAL | |
| Quadratic coefficient in (11) | eq. (11): µ_j² Σ_i (1/4η_i) tanh(η_i/2) x_ij², and σ_j² × the same | `c_sq = h @ X2`, entering as `c_sq*(mu*mu + s*s)` | IDENTICAL | |
| Linear coefficient in (11) | eq. (11): µ_j[Σ_i (1/2η_i) tanh(η_i/2) x_ij Σ_{k≠j} γ_k x_ik µ_k − Σ_i (y_i−½) x_ij] | seq: `c_lin = 2*(h*X[:,j]) @ Xm - yx[j]`, with `Xm` = X m minus column j. Jacobi: `c_lin_all = 2*((h[:,None]*X)*(base[:,None] - X*m[None,:])).sum(0) - yx` | IDENTICAL | 2h_i = tanh(η_i/2)/(2η_i). `base − X·m_j` is exactly r_ij. |
| µ_j objective | eq. (11), first display | `f = (ef + c_lin)*mu + c_sq*(mu²+s²) - log\|s\| + s*e`, with `e = λ√(2/π)e^{−µ²/2s²}`, `ef = λ erf(µ/√2 s)` | EQUIVALENT | f = (11)_µ + [−log σ + σ² c_sq]. The bracket does not depend on µ, so the minimiser in µ at fixed σ is the same. |
| σ_j objective | eq. (11), second display | the same `f` | EQUIVALENT | f = (11)_σ + [µ² c_sq + µ c_lin]. The bracket does not depend on σ. |
| How (µ_j,σ_j) is minimised | Algorithm 1: "(µj,σj) ← L_BFGS obj_fun.at(j)"; p. 7: L-BFGS (ensmallen) | `lap_min`: scipy L-BFGS-B, joint in (µ,σ), analytic gradient, warm start at the current (µ_j,σ_j), scipy default tolerances, `r.success` not checked | EQUIVALENT; tolerances and warm start NOT IN THE PAPER | The gradient matches finite differences to about 1e-9. F_j is strictly convex on σ > 0: E\|µ+σZ\| is convex, c_sq > 0, −log σ is convex. The minimiser is therefore unique, and the warm start and tolerances do not matter. The joint minimum is the fixed point of alternating the two displays of (11). |
| γ_j update: form and signs | eq. (12), p. 7 | `gamma = sigmoid(lodds - fmin)`, with `lodds = log a0 - log b0 + log lam + 0.5` and `fmin = f(µ_j*,σ_j*)` | IDENTICAL (`const='printed'`) | Rearranging (12): logit γ = log(a0/b0) + ½ + log λ − [λσ√(2/π)e + λµ erf − µ yx_j + c_sq(µ²+σ²) + 2µΣh x r − log σ] = `lodds − f`. Each term checked: log(b0/a0) sign ✓, −½ ✓, −log(λσ) split into `+log lam` and f's `−log s` ✓, −µ yx ✓, the tanh sum ✓. |
| γ_j constant `const='derived'` | not in the paper | adds `0.5*log(pi/2)` (+0.2258) to logit γ | NOT IN THE PAPER (correct relative to the model) | Printed eq. (12) keeps the −½ from the Gaussian entropy but drops −½ log(2π) + log 2 = ½ log(2/π). The exact update for the paper's model needs +½ log(π/2) in logit γ, so the code's sign and value are right. The effect is that the prior odds of every coordinate are multiplied by √(π/2) ≈ 1.25, which gives slightly more selection than `printed`. |
| γ cross term under Jacobi | Algorithm 1: `γ ← update_alpha(µ, σ, γ, η, X, Y)` is called after the µ,σ loop, so it receives the new µ and the old γ. p. 7: "updating the objective function parameter values only at the end of each iteration" | `fmins` from `lap_min` uses `c_lin_all`, built from the start-of-iteration m. The cross term is therefore Σ_{k≠j} γ_k^old x_ik µ_k^old | DIFFERENT (reading-dependent) | Read literally, the argument list of `update_alpha` gives Σ_{k≠j} γ_k^old x_ik µ_k^new. The code's choice keeps γ_j optimal for the same objective that produced (µ_j,σ_j). It matches the "objective fixed during the iteration" sentence, but not the literal pseudo-code. The effect is largest in early iterations, when many µ_k move together. |
| η update formula | eq. (13), p. 7 | `eta = sqrt(max(X2 @ (gamma*(mu²+sigma²)) + Xm² - X2 @ (m²), 1e-300))` | EQUIVALENT | (Xm)_i² − Σ_k x_ik² m_k² = Σ_k Σ_{l≠k} (γ_k x_ik µ_k)(γ_l x_il µ_l). The clamp is cosmetic, since the true value is ≥ 0. |
| η timing | Algorithm 1: each iteration starts with η ← eq. (13) from the current (µ,σ,γ), including the initial values | `eta = np.ones(n)` before the loop; η is updated at the end of each iteration | DIFFERENT (first iteration only) | From iteration 2 on, the sequence is identical. In iteration 1 the code uses h = 0.1155. The paper would use η from the initial values (σ0 = 1 for all p), which gives η ≈ 4–16 and h roughly 2–7 times smaller. Measured on 2 test-0 data sets × 2 starts (Jacobi, stop='package'), η(init) instead of η = 1 changes the result from 7–9 selected (FDR 0.71–0.78, ℓ2 1.1–1.6) to 9–69 selected (FDR 0.78–0.97, ℓ2 1.9–15.9). With entropy stopping it reaches different local optima: 14–15 vs. 16–20 selected. |
| Algorithm 1 order (parallel) | Algorithm 1 and p. 7: all (µ_j,σ_j) from one objective, then all γ, objective refreshed at the end of the iteration | `mode='jacobi'`: the objective is built from `base = Xm.copy()`, all p minimisations run, then `gamma = gnew`, then `m`, `Xm`, η | IDENTICAL (apart from the two rows above) | |
| Sequential CAVI | p. 6–7 text: "CAVI alternates between updating η … and then cycling through µj, σj, γj … keeping all other parameters fixed" | `mode='seq'`: Gauss–Seidel; γ_j right after (µ_j,σ_j); running prediction; η once per sweep | IDENTICAL to the p. 6–7 text; DIFFERENT from Algorithm 1 | The paper is internally inconsistent: the text describes sequential CAVI, Algorithm 1 describes parallel updates. The update order (decreasing \|ridge µ0\|, from R) is NOT IN THE PAPER. |
| Initialisation | Algorithm 1: `init_param()`, unspecified | R: `cv.glmnet` ridge, lambda.min → µ0; lasso, lambda.1se support → γ0 = 1 on the support and \|S\|/p elsewhere; σ0 = 1 (`np.ones(P)`). `--no-r`: µ0 = 0, γ0 = ½, order 0..p−1 | NOT IN THE PAPER | |
| Convergence test | Algorithm 1: `while !convergence`, unspecified | stop if max\|ΔH₂(γ)\| ≤ 1e-5, or (`stop='package'`) if `bound()` rises once `it > 6`; `max_iter=1000` | NOT IN THE PAPER | See Possible bugs 1–2. Binary entropy is symmetric about ½, so a flip γ ↔ 1−γ goes undetected (minor). |
| `bound()` | not in the paper; implied by (10) and the JJ bound | `sum(log1p(exp(-eta)) - 0.5*eta) + yx@m − KL_Bern − γ·(…)`, with the Laplace term `log\|σ\| + log λ − λ√(2/π)σe − λ·erf(µ/√2σ) + ½` | NOT IN THE PAPER; differs from the derived ELBO | Two deviations: see Possible bug 1. The Gaussian-slab branch matches −KL(N(µ,σ²) ‖ N(0,λ²)) exactly. |
| Sigmoid clipping | not in the paper | `np.clip(x, -32, 32)` | NOT IN THE PAPER | Harmless: γ ∈ [1.3e-14, 1 − 1.3e-14]. |
| VB (Gauss) slab | p. 7: "Laplace slabs are replaced by standard normal distributions in the prior (9)" | `slab='gaussian'`, N(0, lam²) with lam = 1 | IDENTICAL | |
| VB (Gauss) updates | not given in the paper | σ² = 1/(2c_sq + 1/λ²), µ = −σ² c_lin, logit γ = log(a0/b0) − log λ + log σ + µ²/(2σ²) | NOT IN THE PAPER (derivation checked, correct) | My derivation gives exactly these closed-form CAVI updates. `run_rep` runs this arm in `seq` mode with the same stopping rule; neither is stated in the paper. |
| a0 = b0 = λ = 1 | p. 7 | `fit` defaults `a0=1.0, b0=1.0, lam=1.0`; `run_rep` does not override them | IDENTICAL | |
| Feature-0 skip (`skip_first`, arm `ours_mimic`) | not in the paper | `if not (skip_first and j == 0)` in seq, `gnew[0] = gamma[0]` in Jacobi | NOT IN THE PAPER | j indexes the feature, not the position in `order`. Feature 0 is a true signal in every test. See Possible bug 4. |
| n, p | p. 8 and Table 2 caption: n = 250, p = 500 | `N, P = 250, 500` | IDENTICAL | |
| Design law | Table 1/2 captions: X_ij iid N(0, σ²), σ = 1, 0.25, 2, 0.5 for tests 0–3 | `rng.normal(0, sd, (N, P))` with sd 1, 0.25, 2, 0.5 | IDENTICAL | A new X is drawn for each replicate. Whether X is fixed or redrawn across the 200 runs is NOT IN THE PAPER. |
| θ0, tests 0–3 | Table 2 caption: (0) s=2, θ=2; (1) s=5, θ=4; (2) s=10, θ=6; (3) s=15, θ ~ U(−2,2); placed on 1:s | `TESTS` dict; `th[:s] = val` or `uniform(-2, 2, s)` | IDENTICAL | |
| Replicates | 200 runs (pp. 8–9) | `--reps 0 .. 199` | IDENTICAL (if run as documented) | Seeds (`50056 + r + 9973 t`) are NOT IN THE PAPER. |
| Selection rule for TPR/FDR | p. 8: TPR and FDR named, threshold not stated | `sel = gamma > 0.5` | NOT IN THE PAPER | This is the median-probability-model rule, which is standard. |
| TPR | p. 8 | `tp / max(true.sum(), 1)` | IDENTICAL | |
| FDR | p. 8 | `fp/(tp+fp)`, or 0 if nothing is selected | IDENTICAL; the empty-selection convention is NOT IN THE PAPER | |
| ℓ2 of the posterior mean | p. 8: ‖θ̂ − θ0‖₂ | `thh = gamma*mu`, `norm(thh - th)` | IDENTICAL | E_Q θ_j = γ_j µ_j. |
| MSPE as printed | p. 8: (n⁻¹ Σ_i \|Ψ(x_iᵀθ̂) − Ψ(x_iᵀθ0)\|²)^{1/2} | `sqrt(mean((Ψ(X@thh) − Ψ(X@th))²))` on the training X | IDENTICAL | It is a root, despite the name, exactly as printed. |
| Run time | Table 1 (C++/Rcpp/ensmallen) | `time.perf_counter()` around the Python fit | NOT comparable | |
| 95 % credible intervals | p. 9: "intervals I_j of smallest length such that Q*(θ_j ∈ I_j) ≥ 0.95" | `shortest_interval`: {0} if 1−γ ≥ .95; otherwise the minimum over (a) the symmetric Gaussian interval with mass .95/γ (if γ ≥ .95), (b) the symmetric interval with Gaussian mass M = (.95 − (1−γ))/γ if it contains 0, else the one-sided interval anchored at 0 | IDENTICAL | Brute force over 300 random (γ, µ, σ) with a 4e5-point grid: the code's interval always reaches mass ≥ .95 and is never longer than the brute-force optimum (difference ≤ 0; brute-force grid error ≤ 3e-5). |
| Table 2 aggregation | p. 9: mean ± s.d. over 200 runs of coverage and length, for zero and non-zero coefficients | per data set, `cov[true].mean()`, `length[true].mean()`, `cov[~true].mean()`, `length[~true].mean()` | IDENTICAL | |
| Intervals for the package arms | not in the paper | `shortest_interval(gamma[j], mu[j], max(sigma[j], 1e-12))` | possible bug | See Possible bug 3. |

## Possible bugs

1. **`bound()` is not the ELBO implied by the paper's model.** It is used only for the `stop='package'` test, but it controls when that test fires. There are two deviations:
   - **Sign of the η term.** The η term at η_i² = E(x_iᵀθ)² is log Ψ(η) − η/2 = **−**log1p(e^{−η}) − η/2. The code has `+np.log1p(np.exp(-eta)) - 0.5*eta`.
   - **Missing factor µ.** The prior term needs −γ_j λ **µ_j** erf(µ_j/√2σ_j), the second half of λE|θ|. The code has `- lam * erf(mu / (sqrt2*sigma))`.

   The docstring says this is "the package's variational bound expression". If so, the package shares the deviation. Relative to the paper's model, it is wrong either way.

2. **`stop='package'` stops when the bound *rises*** (`if stop == "package" and it > 6 and nb > old_bound: break`). Everywhere else `bound()` uses the ELBO sign convention, i.e. a quantity to be maximised. With a correct ELBO, sequential CAVI increases it every sweep, so this test would always stop at iteration 7. With the mis-specified bound, it fires whenever that expression happens to tick up.

   What I measured on test-0 data:
   - Starts tried: the code's `--no-r` start, and an sklearn approximation of the glmnet start (not the exact R start; R is not installed here).
   - The rule fired after 8–29 iterations in all 14 runs, both modes, 4 data sets.
   - At the moment it fired, the correct ELBO was still rising by about 0.5–1 nat per iteration and never fell before the stop. (The ELBO was tracked in the 6 zero-start runs.)
   - Stopped results: 7–9 selected, FDR 0.71–0.78, ℓ2 1.1–3.0.
   - Running the same fits to entropy convergence: 13–15 selected, FDR 0.85–0.87, ℓ2 6–8.

   So every arm that uses `stop='package'` reports an unconverged iterate chosen by an artefact: `ours_jac`, `ours_seq`, `ours_jac_der`, `ours_gauss`, `ours_mimic`. That covers the code's "as-published" arm. Only `ours_jac_ent` avoids it.

3. **Negative σ from the package would be clamped to 1e-12** in `metrics` (`max(sigma[j], 1e-12)`). The code's own comments say the package's objective uses log|σ| with no positivity constraint, so its σ "may be negative" and enters only through σ² or |σ|. If the package returns any σ_j < 0, the `pkg_lap`/`pkg_gauss` intervals become degenerate: length ≈ 0, and coverage of a non-zero θ is lost. Use `abs(sigma[j])`. The `ours_*` arms are unaffected because σ ≥ 1e-8 there.

4. **`skip_first` skips feature index 0, not the first coordinate in the update order** (`j == 0` while `j` runs over `order`, and `gnew[0]` in Jacobi). That is correct only if the package's skip is also tied to feature 0 rather than to `update_order[0]`. I cannot check this from the allowed files. Feature 0 is a true signal in all four tests, so the choice affects TPR/coverage in the `ours_mimic` arm.

5. Minor:
   - `lap_min` ignores `r.success`. This is acceptable because F_j is convex.
   - In `seq` mode, `Xm` is updated incrementally for up to 1000 × 500 updates without a periodic `X @ m` refresh. Floating-point drift is negligible here but unbounded in principle.
   - The entropy test cannot see γ ↔ 1−γ flips.

## Summary

The core update formulas follow the paper closely:

- The per-coordinate objective equals both displays of eq. (11) up to terms constant in the variable being optimised. Its gradient and convexity were verified.
- The γ logit equals printed eq. (12) term by term, signs included.
- c_sq and c_lin are exactly the sums in (11).
- The η formula is eq. (13).
- The Gaussian-slab closed form is correct.
- The data generation, ℓ2, the printed MSPE and the smallest-length credible interval are as the paper states. The interval routine was verified by brute force.

**DIFFERENT:**

- Iteration 1 uses η = 1 instead of η computed from the initial values (Algorithm 1). This matters a lot under the code's early stopping.
- In Jacobi mode, the γ cross term uses the old µ_k, whereas the literal `update_alpha(µ, σ, γ, …)` call would use the new µ_k. This is reading-dependent.
- `seq` mode follows the p. 6–7 text, not Algorithm 1. The paper itself is inconsistent here.

**NOT IN THE PAPER:**

- The initialisation (glmnet ridge/lasso, σ0 = 1).
- The update order.
- The convergence rule (entropy tolerance, bound-rise test, max_iter).
- The 'derived' constant. It is correct: printed eq. (12) omits ½ log(2/π).
- The γ > 0.5 selection rule.
- The σ ≥ 1e-8 bound.
- The sigmoid clip.
- Redrawing X for each replicate, and the seeds.
- The feature-0 skip.
- The Gaussian-slab update formulas and their mode.

**Bugs:**

- `bound()` has two errors relative to the derived ELBO: the sign of the log1p(e^{−η}) term and the missing µ in λµ erf.
- The `package` stopping rule fires on a *rise* and so stops unconverged fits.
- `max(sigma, 1e-12)` would break the package arms' intervals if the package returns negative σ.
- `skip_first` is keyed to feature 0, which still needs checking against the package.

## Side observation (beyond the audit, for the replicators)

I ran a check that the paper does not prescribe. In `seq` mode with the Laplace slab and entropy stopping from the zero start, I replaced eq. (12)'s fixed log(a0/b0) with the standard mean-field term for w ~ Beta(a0,b0): ψ(a0+Σγ) − ψ(b0+p−Σγ), updated every sweep. On 2 data sets per test this gave:

| test | selected | FDR | ℓ2 | MSPE | non-zero coverage | non-zero length |
|---|---|---|---|---|---|---|
| 0 | 2 | 0 | 0.29–0.30 | 0.036–0.039 | 1.00 | 0.61–0.62 |
| 1 | 5–6 | 0–0.17 | 1.3–2.6 | 0.033–0.097 | 1.00 | 2.2 |
| 2 | 10 | 0 | 13.7–14.1 | 0.07–0.08 | 0.00 | 0.43 |
| 3 | 5 (TPR 0.33) | 0 | 2.0–2.9 | 0.15–0.20 | 0.27–0.33 | 0.43–0.52 |

Test 2's ℓ2 ≈ 14 with coverage 0 means heavy shrinkage.

By contrast, the code's converged printed-eq.-(12) fit on test 0 selects 13–15 variables with FDR ≈ 0.87.

So the treatment of w changes the operating point far more than any of the items above. It is a candidate explanation for gaps against Table 1, but the evidence is weak: 8 data sets and a non-paper start. The Table 2 lengths (e.g. 2.87 for test 0) are not reproduced by this variant either. This is a hypothesis, not a finding about the code.
