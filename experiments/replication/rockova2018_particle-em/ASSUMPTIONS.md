# Assumptions — rockova2018_particle-em

Written 2026-12-17, before the code.

## Missing values we supplied

| # | Quantity | Paper says | We chose | Basis | Alternatives tried | Sensitivity |
|---|---|---|---|---|---|---|
| A1 | scaling of X, centring of Y in sec. 6.1 | "standardized predictors", Y centred (sec. 2); drawn from N(0, Σ) (sec. 6.1) | columns centred and scaled to variance 1, Y centred | sec. 2 | raw X and Y (D1) | low: counts +3 %, shares −0.03 |
| A2 | order of one-site updates | "For j = 1…p and k = 1…K" (Table 1) | feature outer, particle inner | Table 1 as printed | particle outer (D2) | none |
| A3 | sweeps per M-step | repeat until no switch; "a single cycle would be enough to improve" | until a sweep changes nothing, at most 100 | Table 1 | one sweep (D3) | low to moderate: counts −17 % at λ 1 |
| A4 | starting weights | not stated | 1/K | sec. 5.1 uses 1/K | — | low |
| A5 | US crime: transformation | not stated; cites Raftery et al. 1997 | all variables but So logged, then standardised | Greenaway 2019 sec. 3.4.1 for the same data | logged, y centred only; not logged (`crime.txt`) | **high**: 1 to 7 sets, share 0.03 to 0.99 |
| A6 | US crime: σ² | not stated | residual variance of the least-squares fit with all features, held fixed | closest to the "known σ²" of sec. 6 | σ² = 1 (`crime.txt`); eq. 28 not tried | **high** |

## Values fitted once
None.

## Deliberate departures ("with our change" run, for the comparison on our problems)
- The target there is our posterior: exact zeros instead of a narrow spike, slab variance 1, fixed inclusion probability 5/p, known σ.
- So v1 = 1, the prior odds are fixed, and v0 goes down a path towards 0 with warm starts (the paper's dynamic version, sec. 3.3).
- The sets found are weighted by **our exact** posterior, which is the best possible weighting. Every choice favours Particle EM.

## Changes after the first run
- 2026-12-17, after the as-published run: alternative readings D1–D6, see `PREDICTION_fewer-sets.md` and `PREDICTION_beta11.md`. None adopted.
- 2026-12-17, after a first look at problems 1–10 at 15 features: the all-zero start added to `compare_a2.py` (in the method's favour).
