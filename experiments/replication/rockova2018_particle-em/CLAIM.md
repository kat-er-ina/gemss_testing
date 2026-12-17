# Replication claims — rockova2018_particle-em

> Written **before** any implementation or run, and committed (2026-12-17). Rules: `replicate` skill, `rules.md`. Profile: `../PROFILE.md`.

## Reference

- V. Ročková, "Particle EM for Variable Selection", Journal of the American Statistical Association 113(524):1684–1697, 2018.
  DOI 10.1080/01621459.2017.1360778
- Citation verified: Crossref and the title page, 2026-12-17.
- Paper: `~/agents/library/rockova2018_particle-em.pdf`, note beside it; open supplement (25 June 2017) read.
- No public code: Greenaway's thesis (2019, sec. 3.4.2) used an R package `PEM` obtained from the author privately.

## Method under replication

Approximates the posterior over feature sets π(γ | Y) by K weighted feature sets ("particles"). Coefficients and inclusion rate are integrated out
by an EM scheme; the entropy of the weighted list, with strength λ, keeps particles from sitting on the same set. It learns **which**
sets are in the list and their weights, not a spread around them.

## System as published

| field | value | location |
|---|---|---|
| model | Y = Xβ + ε, ε ~ N(0, σ²I), **σ² = 1 known** in sec. 6 | sec. 2, sec. 6 |
| prior | β_i \| γ_i ~ N(0, v1) or N(0, v0), not scaled by σ²; γ_i ~ Bern(θ), θ ~ Beta(1, p) | eq. 2, sec. 6.1 |
| low-dimensional example | n = 50, p = 12, four blocks of three, correlation 0.9 inside a block, 0 between; β0 = 1.3 on the first of each block | sec. 6.1 |
| US crime | p = 15, n = 47 | supplement sec. 3 |

## Scenario as published

- Low-dimensional, repeated: 100 repetitions, "generating new responses Y and starting values Γ(0)", so **one** X (sec. 6.1.1).
- US crime: one data set, every one of the 2^15 sets evaluated.

## Method settings as published

| setting | low-dimensional | US crime |
|---|---|---|
| v0, v1 | 0.1, 100 | 0.01, 100 |
| K | 10, 50, 100 | 500 |
| λ | 0, 1, 2, 3 | 1, 3 |
| start | independent Bernoulli(0.1) | all zero |
| stopping | no switch in two consecutive iterations (Table 1) | same |

## Checks before coding

- **Arithmetic consistent?** Text and Figure 2 agree for the single example (7 sets / 61.78 %, 57 / 95.05 %). Table 3 is means over 100 others: no conflict.
- **Convention traps:** X "standardized" (sec. 2) against drawn from N(0, Σ) (sec. 6); the slab variance not multiplied by σ²; λ enters as λ / w_k.
- **Does it measure what it scores against?** Yes: every set is enumerated and the share of posterior mass is exact.

## Claims to reproduce

Table 3, p. 1694 (page image read), 📄, means over 100 repetitions, no spread printed:

| K | λ | distinct sets | share of posterior | most probable set found (of 100) |
|---|---|---|---|---|
| 10 | 0 / 1 / 2 / 3 | 4.22 / 8.98 / 9.97 / 10 | 0.57 / 0.77 / 0.70 / 0.66 | 88 / 97 / 95 / 91 |
| 50 | 0 / 1 / 2 / 3 | 9.26 / 33.51 / 46.93 / 48.77 | 0.76 / 0.94 / 0.93 / 0.90 | 99 / 100 / 100 / 100 |
| 100 | 0 / 1 / 2 / 3 | 12.03 / 59.33 / 89.16 / 95.7 | 0.82 / 0.97 / 0.97 / 0.96 | 99 / 100 / 100 / 100 |

**Tolerance for C1 and C2.** The paper used one draw of X and prints no spread. We draw 20 X, 100 repetitions each. A value passes if the paper's number lies
in the range of our 20 per-X means widened by the printing precision (0.005 for shares, 0.005 for counts); undecidable if it is outside by
less than 10 % of the paper's value; fail otherwise.

### C1 — share of the posterior captured
- **Claimed:** the 12 shares above. **Kind:** absolute. C1 passes if ≥ 10 of 12 pass and none fails.

### C2 — number of distinct sets
- **Claimed:** the 12 counts above. **Kind:** absolute. Same rule.

### C3 — interacting beats independent
- **Claimed:** share at λ = 1 > λ = 0 for K = 10, 50, 100. **Kind:** ordering. Passes if the mean paired difference is > 0 with its 95 % interval
  (over the 20 X) excluding 0, in all three.

### C4 — λ = 1 is the right balance
- **Claimed:** at K = 10 the share falls from λ = 1 to 2 to 3. **Kind:** ordering, scored as C3.

### C5 — US crime data
- **Claimed:** λ = 1: 28 distinct sets with 49.05 % of the posterior; λ = 3: 91.51 % (supplement sec. 3, text). **Kind:** absolute, one run, no randomness
  (zero start).
- **Tolerance:** share within ±0.05 and count within ±20 % at λ = 1. Wide, because the treatment of σ² and the scaling of the data are not stated.

**Not attempted now:** Table 4 (p = 200). Its reference is a long MCMC run per repetition, and our comparison is at 15–20 features. To be
decided at the scale step.

## Not reproduced if

C3 fails, or both C1 and C2 fail.

## Where we expect trouble

- US crime: σ² and the data transformation are not given, so C5 may depend on our choice.
- Order of the one-site updates (features first or particles first), and how many sweeps per M-step.
- Particles whose weight is practically zero: λ / w_k has to be computed as a limit.
