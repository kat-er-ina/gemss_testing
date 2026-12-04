"""Sec. 50.32: are the classification labels linearly separable, as the model sees them?

The logistic target has no intercept and takes X as generated (logits = X z), so the labels t = 2y - 1 are separable
iff some z has t_i x_i z >= 1 for all i. Solved as min total slack (scipy linprog, HiGHS), zero iff separable. Data come from
prior_rq1.task_data, i.e. exactly the labels the fits see (label noise = response noise before the median threshold).

  python diagnostics/separability.py --n 100 400 1000 --s 0 0.3 1 --seeds 126 ... --out sep.csv
Writes one row per (structure, n, p, s, seed): separable (0/1), the minimal total hinge slack and the number of
points that no z can put on the right side with margin (0 when separable).
"""
import argparse, os, sys, types
import numpy as np, pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prior_rq1 as R                                    # noqa: E402


def separable(X, y, tol=1e-6):
    """min sum xi s.t. t_i x_i z >= 1 - xi_i, xi >= 0 (always feasible and bounded): separable iff the optimum is 0.
    Returns (separable, total slack, number of points with slack > tol)."""
    t = 2.0 * np.asarray(y, float).ravel() - 1.0
    X = np.asarray(X, float); n, p = X.shape
    A = np.hstack([-(t[:, None] * X), -np.eye(n)])
    c = np.concatenate([np.zeros(p), np.ones(n)])
    r = linprog(c, A_ub=A, b_ub=-np.ones(n), bounds=[(None, None)] * p + [(0, None)] * n, method="highs")
    if r.status != 0:
        raise RuntimeError(f"linprog status {r.status}: {r.message}")
    xi = r.x[p:]
    return int(r.fun < tol), float(r.fun), int(np.sum(xi > tol))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generators", nargs="+", default=["latent", "equicorr", "distinct"])
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--p", type=int, default=200)
    ap.add_argument("--s", type=float, nargs="+", default=[0.0, 0.3, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for g in a.generators:
        for n in a.n:
            for s in a.s:
                spec = types.SimpleNamespace(generator=g, n=n, p=a.p, rank=2, overlap=4, binarize=True, y_noise=s)
                for seed in a.seeds:
                    X, y, _, _ = R.task_data(spec, seed)
                    sep, slack, nviol = separable(X, y)
                    rows.append(dict(structure=g, n=n, p=a.p, s=s, seed=seed, separable=sep, slack=slack, n_viol=nviol,
                                     frac_pos=float(np.mean(y))))
                last = rows[-len(a.seeds):]
                print(f"{g:8s} n {n:5d} s {s:3.1f}: separable {np.mean([r['separable'] for r in last]):.2f}, "
                      f"violating points median {np.median([r['n_viol'] for r in last]):.0f}", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
