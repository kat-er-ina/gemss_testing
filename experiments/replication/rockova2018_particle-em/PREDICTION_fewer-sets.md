# Prediction — why do we keep fewer distinct sets? (written 2026-12-17, after the first as-published run, before these runs)

**Known so far.** Shares: 10 of 12 pass. Distinct sets: too few in every cell, also at λ = 0 (3.1 / 5.8 / 7.1 against 4.2 / 9.3 / 12.0), where particles do not
interact. So at least part of the cause is not the repulsion.

| Run | Change | Expected | Would disprove it |
|---|---|---|---|
| D1 | X and Y as drawn, not standardised (A1) | small change, under 10 % in the counts | counts at λ = 0 rise to the paper's |
| D2 | particles in the outer loop (A2) | no effect at λ = 0; small at λ = 1 | a large change at λ = 1 |
| D3 | one sweep per M-step instead of sweeps until nothing changes (A3) | no effect at λ = 0; slightly more sets at λ = 1 | a drop |
| D4 | weights not divided among copies (w_k = the weight of its set, eq. 27 without n_k) | fewer sets at λ = 1 | more sets |
| D5 | raw data **and** inclusion rate fixed at 0.5 | more sets at λ = 0: larger sets have more local optima | no rise |

If none reaches the paper's counts at λ = 0, the gap stays open and the verdict says so. The comparison on our problems then uses the reading that does best
for Particle EM, and λ = 1, 2 and 3.

## Outcome (2026-12-17)

- D1–D4: no real change (D4 raises the counts only at λ ≥ 2). As predicted for D1–D3; none reaches the paper's counts at λ = 0.
- D5 (inclusion rate fixed at 0.5): counts close to the paper in all 12 cells (4.0 / 8.9 / 10.0 / 10.0 against 4.2 / 9.0 / 10.0 / 10), but the shares collapse (0.10 against 0.57).
  So the paper's runs behave as if the prior favoured larger sets than Beta(1, p) does.
