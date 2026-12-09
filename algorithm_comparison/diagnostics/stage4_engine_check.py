"""Plan sec. 50.66: the compiled engine of explicit_mix (GEMSS-pm) against the Python reference path.
E1  one step from the same state and the same draws: overlap terms and one damped coupled sweep agree to 1e-10
    (Gaussian and logistic, K 12, n 150, p 487).
E2  timing per fit (K 12, 300 iterations, S 256, n 150; logistic and Gaussian) at p 220, 487, 1000, 5000 (Python path
    only up to p 487).
(E3, the refits of the 750 datasets, uses stage4_li_check.py / stage4_logit_check.py --engine numba.)
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "wrappers"))
import explicit_mix as em


def data(n, p, lik, seed):
    r = np.random.default_rng(seed)
    c = r.standard_normal((n, 5))
    X = np.repeat(c, p // 5 + 1, axis=1)[:, :p] + 0.7 * r.standard_normal((n, p))
    X = (X - X.mean(0)) / X.std(0)
    b = np.zeros(p); b[r.choice(p, 5, replace=False)] = 1.5
    eta = X @ b
    y = (r.random(n) < 1 / (1 + np.exp(-eta))).astype(float) if lik == "logistic" else eta + r.standard_normal(n)
    return X, y


def state(m, seed):
    """Overlapping components: a shared random state plus small per-component perturbations (so responsibilities are
    not one-hot and the overlap terms are non-trivial)."""
    r = np.random.default_rng(seed)
    K, p = m.alpha.shape
    la0 = r.normal(-2, 1.5, p); mu0 = r.normal(0, 1, p); v0 = r.uniform(0.05, 1, p)
    m.alpha = em.expit(la0[None] + 0.002 * r.standard_normal((K, p)))
    m.mu = mu0[None] + 0.002 * r.standard_normal((K, p)); m.v = v0[None] * np.exp(0.002 * r.standard_normal((K, p)))
    lw = r.normal(0, 0.5, m.K); m.lw = lw - em._lse(lw, 0)
    if m.lik == "logistic":
        for k in range(m.K):
            m.update_xi(k)


def main():
    worst = 0.0
    for lik in ("gaussian", "logistic"):
        X, y = data(150, 487, lik, 1)
        ms = {e: em.ExplicitMixture(X, y, K=12, omega=None, seed=7, lik=lik, engine=e) for e in ("python", "numba")}
        for e in ms:
            state(ms[e], 3)
        o = {e: ms[e].overlap_terms(4, 256) for e in ms}
        print(f"   overlap present: mean |Phi0| {np.mean(np.abs(o['python'][0])):.3e}, mean |E Phi1'| "
              f"{np.mean(np.abs(o['python'][2])):.3e}, D_k {o['python'][4]:.3f}")
        d1 = max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in zip(o["python"], o["numba"]))
        for e in ms:
            ms[e].update_component(4, 256, 0.5)
        d2 = max(float(np.max(np.abs(getattr(ms["python"], x) - getattr(ms["numba"], x)))) for x in ("alpha", "mu", "v"))
        worst = max(worst, d1, d2)
        print(f"E1 {lik}: overlap terms max |diff| {d1:.2e}; one coupled sweep max |diff| {d2:.2e}")
    print(f"E1 -> {'pass' if worst <= 1e-10 else 'FAIL'}")
    _ = em.ExplicitMixture(*data(50, 20, "gaussian", 0), K=2, engine="numba").fit(n_iter=2, S=8)   # compile once
    for lik in ("gaussian", "logistic"):
        for p in (220, 487, 1000, 5000):
            X, y = data(150, p, lik, 2)
            for e in (("python", "numba") if p <= 487 else ("numba",)):
                m = em.ExplicitMixture(X, y, K=12, omega=None, seed=1, lik=lik, engine=e)
                t0 = time.perf_counter()
                m.init_screened(sweeps=30); m.meanfield_multistart(0); m.fit(n_iter=300, S=256)
                print(f"E2 {lik:8s} p {p:5d} {e:6s}: {time.perf_counter() - t0:7.1f} s per fit; "
                      f"solutions {len([s for s in m.solutions() if s[1] >= 0.01])}, size {m.pip().sum():.1f}", flush=True)


if __name__ == "__main__":
    main()
