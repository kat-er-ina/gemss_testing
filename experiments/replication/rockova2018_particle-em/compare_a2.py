"""Particle EM "with our change" (ASSUMPTIONS.md) on the exact problems of COMPARISON_PLAN secs. 50.74-50.98: how much of the
exact posterior over feature sets do its K single sets hold? Same target as ours: exact zeros, slab variance 1, fixed inclusion
probability 5/p, known noise. v0 goes down a path with warm starts. In its favour: exact weights, best point of the path and
best of 6 starts (5 random, 1 all-zero; the paper uses both kinds) chosen by the captured mass itself, lambda 1, 2, 3 all reported. No list of N single sets can hold more than the
N most probable ones (column top). Ours: K components, KL = -log(mass) on the same scale.
compare_a2.py --dataset D --gsize G --seeds ... --out x.csv"""
import argparse, os, sys, time, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); DG = os.path.join(HERE, "..", "..", "..", "algorithm_comparison", "diagnostics")
sys.path.insert(0, DG); sys.path.insert(0, HERE)
import pem, a2_exact as a2, explicit_mix as em
PATH = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)

ap = argparse.ArgumentParser(); ap.add_argument("--dataset"); ap.add_argument("--gsize", type=int); ap.add_argument("--seeds", type=int, nargs="+"); ap.add_argument("--out")
a = ap.parse_args(); rows = []
for s in a.seeds:
    X, y, sigma, *_ = a2.design(a.dataset, s, a.gsize); p = X.shape[1]
    ex = em.exact_posterior(X, y, sigma, a2.TAU, 5 / p)
    code = ex["masks"] @ (1 << np.arange(p)); P = np.empty(2 ** p); P[code] = np.exp(ex["logprob"]); top = np.cumsum(np.sort(P)[::-1])
    mods = [pem.Model(X, y, v0, a2.TAU ** 2, sigma2=sigma ** 2, omega=5 / p) for v0 in PATH]
    for K in (10, 50, 100, 200):
        for lam in (1.0, 2.0, 3.0):
            t0 = time.perf_counter(); best = (-1,)
            for i in range(6):
                q = np.random.default_rng((50098, s, len(a.dataset), p, K, i)); G = [int(v @ (1 << np.arange(p))) for v in (q.random((K, p)) < (0.1 if i < 5 else 0.0)).astype(int)]
                for v0, m in zip(PATH, mods):
                    G, w, _ = pem.particle_em(m, G, lam); u = list(set(G)); best = max(best, (float(P[u].sum()), len(u), v0))
            rows.append(dict(dataset=a.dataset, seed=s, p=p, K=K, lam=lam, mass=best[0], sets=best[1], v0=best[2], top=float(top[K - 1]), sec=time.perf_counter() - t0))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    d = pd.DataFrame(rows)[lambda d: d.seed == s]; print(a.dataset, s, p, d.pivot(index="K", columns="lam", values="mass").round(3).to_dict("index"), flush=True)
