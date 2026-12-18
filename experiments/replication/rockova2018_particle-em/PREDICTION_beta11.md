# Prediction — the runs in sec. 6.1 used θ ~ Beta(1, 1), not Beta(1, p) (written 2026-12-17, before the run)

**Why.** Figure 2 (p. 1694) shows a visited set at model index 4095, the set with all 12 features, at probability ≈ 0.056 (read off the figure, ± 0.005), and the
empty set at ≈ 0.105. Under Beta(1, 12) the full set has prior probability 4e-7, so it cannot get 5 %. Under Beta(1, 1) the full and
the empty set both have prior 1/13. D5 also points to a prior that allows larger sets.

| Run | Change | Expected | Would disprove it |
|---|---|---|---|
| D6 | θ ~ Beta(1, 1) | counts **and** shares of Table 3 inside our range in most cells; the full set at a few per cent | counts stay as low as with Beta(1, p), or the shares collapse as in D5 |

If confirmed: the paper is INCONSISTENT (printed prior against its own figure). The as-published verdict stays that of the Beta(1, p) run; this run is reported beside it.

## Outcome (2026-12-17)

**Disproved.** With Beta(1, 1) the counts stay far too low (29 against 59 at K = 100, λ = 1) and the shares get worse (C1 fails). The full set has probability 0.0 under this
prior too, so it does not explain Figure 2 either. The gap in the number of distinct sets stays unexplained.
