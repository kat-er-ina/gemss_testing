# Prediction — converged (second run, written 2026-12-08 before the run)

- **What this run tests:** whether the first run's as-published failure survives the audit's fixes, i.e. whether the
  printed method (eq. 12 with w fixed at a0/(a0 + b0) = ½), run to convergence, reproduces Table 1.
- **Change from the first run:** the audit's corrections, as one package. The two parts are needed together for an
  as-published run.
  - η from the initial values before the first update (Algorithm 1 and the p. 6–7 text), not η = 1.
  - Stopping by the entropy rule only (max |ΔH₂(γ)| ≤ 1e−5, cap 1 000), not the package's bound-rise test, which the
    audit showed stops unconverged fits.
  - Readings: Jacobi (Algorithm 1) with the γ cross term from the iteration's objective (`ours_jac`) or literally after
    the loop (`ours_jac_new`), and sequential (the p. 6–7 text, `ours_seq`).
- **Expected:**
  - C2–C4 still fail for every fixed-w arm: FDR ≥ 0.8 and ℓ2 ≥ 3 on Test 0, worse than the first run.
  - The Jacobi arms hit the 1 000-iteration cap in ≥ 50 % of Test 0 runs.
- **Why:** with w fixed at ½ the prior odds of inclusion are 1 for every coordinate. The first run's lower FDR (0.73)
  came from stopping early: in the audit's test runs, stopped fits had FDR 0.71–0.78 and converged ones 0.85–0.87.
  Parallel coordinate updates in a correlated design tend to oscillate.
- **This would prove the idea wrong:** a converged fixed-w arm with Test 0 FDR ≤ 0.1. The fixes would then rescue the
  printed method.

---

## Outcome

**2026-12-08.** Second run: 160 RCI jobs, Tests 0–3 × 200 data sets (code `9e515f6`; `second_run_score.txt`).

- **Result:**
  - ✅ Converged fixed-w arms on Test 0:
    - `ours_jac`: FDR 0.857, ℓ2 7.44, MSPE 0.282;
    - `ours_jac_new`: about the same;
    - `ours_seq`: FDR 0.846, ℓ2 7.01, MSPE 0.275.
  - C2–C4 fail for all of them.
  - ✅ Share of fits hitting the 1 000-iteration cap: `ours_jac` 38.5 % on Test 0 (92 % on Tests 1 and 3, 0 % on
    Test 2); `ours_jac_new` and `ours_seq` 0 %.
- **Matches the prediction?** Mostly.
  - FDR ≥ 0.8 and ℓ2 ≥ 3: yes, and worse than the first run's stopped fits (FDR 0.73, ℓ2 1.65).
  - "Jacobi hits the cap in ≥ 50 % of Test 0 runs": no, 38.5 % (92 % on Tests 1 and 3); the literal-γ Jacobi reading
    converges.
- **What follows:**
  - The printed method, with w fixed at ½, does not reproduce Table 1 under any update reading once run to
    convergence. The first run's better numbers came from the package's faulty stopping test.
  - ❓ With prior odds 1 per coordinate on p = 500 > n = 250 (separable labels), the converged fits keep about 12
    false positives with large coefficients.
