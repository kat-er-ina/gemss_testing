# Prediction — ca-empirical (diagnostic run, written 2026-12-08 before the run)

**Known when written:**
- Under the package's empirical Beta(ŝ, p − ŝ) prior, the package and our implementation agree on every Test 0 mean to
  within 0.004 (FDR, ℓ2, MSPE, number selected).
- The package's negative σ fall only on excluded coordinates there (`PREDICTION_sigma-sign.md`).
- CA1 (Beta(1, 1)) failed because the package lands on the negative-σ branch for selected coordinates.

**What this run tests:** whether our implementation computes what the package computes where the package's sign defect
does not reach the selected coordinates.

**Change from the CA1 run (one thing):** the inclusion prior, Beta(1, 1) → the package's default Beta(ŝ, p − ŝ).
Everything else as CA1: identical data, start and order; package-matching reading (sequential, feature-0 skip,
printed constant); σ > 0.

**Expected result:** the CA1 criteria pass in ≥ 90 % of 50 Test 0 data sets: max |Δγ| ≤ 0.05, identical selections, µ
of the jointly selected coordinates within 5 %.

**Why:** the selected coordinates have σ > 0 in both, so the objectives and the optimisers coincide there. On excluded
coordinates both give γ ≈ 0, whatever the sign of σ, so Δγ stays small.

**This would prove the idea wrong:** identical selections in < 50 % of data sets, or median max |Δγ| > 0.1. Our
updates would then differ from the package's beyond the sign defect.

---

## Outcome

**2026-12-08.** 2 RCI jobs, 50 Test 0 data sets (code `2bad27d`, `diag_rep.py --ca-emp`).

- **Result:** ✅ CA criteria under the empirical prior:
  - max |Δγ| ≤ 0.05 in **94 %** of data sets (median 0.004, worst 0.13);
  - identical selections in **100 %**;
  - µ of the jointly selected within 5 % in **98 %** (median 0.2 %, worst 6.7 %).
- **Matches the prediction?** Yes: all three ≥ 90 %.
- **What follows:**
  - Our implementation computes what the authors' package computes, wherever the package's negative-σ defect does not
    reach the selected coordinates.
  - The CA1 failure under Beta(1, 1) is attributed to that defect (`PREDICTION_sigma-sign.md`), not to our updates.
  - Stage ③ (our implementation on the battery data) can use our code with a sparse inclusion prior.
