# Replication result — rockova2018_particle-em

## Verdict: PARTLY REPRODUCED · GAPS FILLED (6)

The share of the posterior that Particle EM captures, and its gain over independent runs, are reproduced; the number of distinct sets it keeps is
about half of what the paper reports, for a reason we did not find.

## Claim by claim (as-published run)

| Claim | Kind | Claimed 📄 | Ours ✅ | Result |
|---|---|---|---|---|
| C1 share captured, 12 cells | absolute | e.g. 0.57 / 0.77 (K 10, λ 0 / 1), 0.82 / 0.97 (K 100) | 0.50 / 0.60, 0.73 / 0.87 (range over 20 X contains 10 of 12; 2 undecidable) | **pass** |
| C2 distinct sets, 12 cells | absolute | e.g. 8.98, 33.51, 59.33 (λ 1, K 10 / 50 / 100) | 4.95, 14.6, 22.6 | **fail** (10 of 12 fail, 2 undecidable) |
| C3 interacting beats independent | ordering | yes | +0.096 ± 0.011, +0.121 ± 0.015, +0.136 ± 0.014 | **pass** |
| C4 λ = 1 best at K 10 | ordering | 0.77 > 0.70 > 0.66 | λ 2 beats λ 1 by 0.079 ± 0.007; λ 3 below λ 2 | **fail** |
| C5 US crime | absolute | 28 sets, 49.05 %; λ 3: 91.51 % | 7 sets, 28.7 %; λ 3: 98.1 % | **fail** (settings not stated) |

Our means are below the paper's in 11 of 12 share cells; they pass because results depend strongly on the one X drawn.

## Diagnosis

Open. Tested one at a time (`PREDICTION_*.md`, both with outcomes): raw instead of standardised data, update order, one sweep per step, weights not divided among
copies, Beta(1, 1) prior. None raises the counts to the paper's. Fixing the inclusion rate at 0.5 gives the paper's counts in all 12 cells but a far
too small share (0.10 against 0.57). ❓ This suggests a difference in how the prior odds enter the updates; not confirmed.
- **Our implementation may deviate.** Checks P1–P4 (`check_pem.py`) pass: posterior, entropy term, objective never falls. No independent audit was made.
- **The paper may depend on unreported conditions.** Figure 2 shows a visited set at index 4095 (all features) with probability ≈ 0.056, which
  neither Beta(1, p) nor Beta(1, 1) gives in our simulations.

## Effort log

2026-12-17, about an hour: implementation, as-published run, 6 alternative readings. Stopped because our comparison also contains an upper bound that no
list of single sets can exceed. Next would be: an audit by a fresh reader, asking the author for the `PEM` package (advisor's decision), Table 4.

## Tolerance or scoring changes
None.

## What the paper does not say
σ² and data preparation for the US crime example; the starting weights; how strongly the result depends on the design drawn (share at K 10, λ 1: 0.39 to 0.78 over our 20 X).

## With our change: use as a baseline on our problems (`compare_a2.py`)

Cite as "our implementation of Particle EM (partly reproduced)". Same target as our method; every choice favours Particle EM (exact weights, best
of 6 starts and of 7 spike widths chosen by the captured mass itself). Because C2 fails, λ = 2 and 3 are run too and the best λ per problem is
reported. Results: COMPARISON_PLAN sec. 50.99.

## Provenance
- commit: the one adding this file · seeds in the scripts · 2026-12-17
```bash
python check_pem.py; python run_claims.py table3; python run_claims.py crime; python run_claims.py diag; python run_claims.py beta11
python compare_a2.py --dataset diabetes --gsize 3 --seeds 1 2 3 --out x.csv
```
