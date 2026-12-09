"""Plan sec. 50.70 checks for GEMSS-pm's learned noise precision (explicit_mix learn_noise=True).

N1  closed-form E_{q_k q(s)} of the Gaussian loss with learned noise, s/2 ||y - X beta||^2 - (n/2) log s, equals its
    Monte Carlo value (4 s.e.).
N2  K = 1, learned q(omega) and q(s): the CAVI fixed point is stationary in logit alpha, mu, log v, log a, log b,
    log nc, log nd (finite differences of the exact objective; max |grad| < 1e-5).
N3  learn_noise=False reproduces the previous code (explicit_mix at --head) bit for bit (alpha, mu, v, weights after a
    coupled fit).
N4  sigma recovery, no runaway (the sec. 50.27 lesson: a learned scale ran away at p 5000): synthetic AR(0.5) X, n 100,
    p 200 / 1000 / 5000, 5 effects, PVE 0.8, y standardised (true sigma = 1 / sd(raw y)); K 1 (3 replicates) and K 12
    (1 replicate) per p; sigma_hat / sigma_true in [0.67, 1.5] for every fit.
Usage: pm_noise_check.py --head <path to the previous explicit_mix.py>
"""
import argparse, importlib.util, os, sys, time
import numpy as np
from scipy.special import digamma

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "wrappers"))
import explicit_mix as em                                  # noqa: E402


def toy(n, p, seed, rho=0.5, S=5, pve=0.8):
    r = np.random.default_rng(seed)
    X = np.empty((n, p)); X[:, 0] = r.standard_normal(n)
    for j in range(1, p):
        X[:, j] = rho * X[:, j - 1] + np.sqrt(1 - rho ** 2) * r.standard_normal(n)
    X = (X - X.mean(0)) / X.std(0)
    eff = np.sort(r.choice(p, S, replace=False)); b = r.normal(0, 1, S)
    eta = X[:, eff] @ b; b *= np.sqrt(pve / eta.var()); eta = X[:, eff] @ b
    y = eta + r.normal(0, np.sqrt(1 - pve), n)
    sd = y.std()
    return X, (y - y.mean()) / sd, np.sqrt(1 - pve) / sd, eff          # true sigma on the standardised y


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--head", required=True); a = ap.parse_args()
    ok = {}
    # N1
    X, y, _, _ = toy(60, 8, 1)
    m = em.ExplicitMixture(X, y, K=3, tau=1.0, omega=None, seed=1, learn_noise=True)
    r = np.random.default_rng(2)
    m.alpha = r.uniform(0.2, 0.8, (3, 8)); m.mu = r.normal(0, 1, (3, 8)); m.v = r.uniform(0.05, 0.5, (3, 8))
    m._set_noise(31.0, 9.0)
    k = 2; N = 400000
    g, beta = m.sample(k, N)
    sprec = r.gamma(m.nc, 1.0 / m.nd, N)
    loss = 0.5 * sprec * ((y[None] - (g * beta) @ X.T) ** 2).sum(1) - 0.5 * len(y) * np.log(sprec)
    Eell = m.comp_L()[k] - m.comp_KL()[k]
    se = loss.std() / np.sqrt(N)
    ok["N1"] = abs(loss.mean() - Eell) <= 4 * se
    print(f"N1 E loss: closed form {Eell:.4f}, MC {loss.mean():.4f} +/- {se:.4f} -> {'pass' if ok['N1'] else 'FAIL'}")
    # N2
    m1 = em.ExplicitMixture(X, y, K=1, tau=1.0, omega=None, seed=0, learn_noise=True)
    for _ in range(20000):
        A0 = m1.alpha.copy(); M0 = m1.mu.copy(); a_ = m1.a; nd_ = m1.nd
        m1.update_component(0, 0, 1.0, coupled=False); m1.update_omega(); m1.update_noise()
        if max(np.max(np.abs(m1.alpha - A0)), np.max(np.abs(m1.mu - M0)), abs(m1.a - a_), abs(m1.nd - nd_)) < 1e-14:
            break
    obj = lambda: float(m1.comp_L()[0] + m1.kl_omega() + m1.kl_noise())
    P0 = (m1.alpha.copy(), m1.mu.copy(), m1.v.copy(), m1.a, m1.b, m1.nc, m1.nd)
    def reset():
        m1.alpha, m1.mu, m1.v = P0[0].copy(), P0[1].copy(), P0[2].copy(); m1.a, m1.b = P0[3], P0[4]
        m1._set_noise(P0[5], P0[6])
    h = 1e-5; grads = []
    for j in range(X.shape[1]):
        for name in ("alpha", "mu", "v"):
            if name == "alpha" and not (1e-6 < P0[0][0, j] < 1 - 1e-6):
                continue
            vals = []
            for sg in (1, -1):
                reset()
                if name == "alpha":
                    m1.alpha[0, j] = em.expit(em._logit(P0[0][0, j]) + sg * h)
                elif name == "mu":
                    m1.mu[0, j] += sg * h
                else:
                    m1.v[0, j] *= np.exp(sg * h)
                vals.append(obj())
            grads.append((vals[0] - vals[1]) / (2 * h))
    for name in ("a", "b", "nc", "nd"):
        vals = []
        for sg in (1, -1):
            reset()
            if name in ("a", "b"):
                setattr(m1, name, getattr(m1, name) * np.exp(sg * h))
            else:
                nc, nd = P0[5], P0[6]
                m1._set_noise(nc * np.exp(sg * h) if name == "nc" else nc, nd * np.exp(sg * h) if name == "nd" else nd)
            vals.append(obj())
        grads.append((vals[0] - vals[1]) / (2 * h))
    reset()
    gmax = float(np.max(np.abs(grads)))
    ok["N2"] = gmax < 1e-5
    print(f"N2 K=1 q(omega) + q(s) stationary: max |grad| {gmax:.2e} (sigma_hat {m1.sigma_hat():.4f}) -> "
          f"{'pass' if ok['N2'] else 'FAIL'}")
    # N3
    import shutil, tempfile                            # a fresh copy each run: numba's on-disk cache of a module
    td = tempfile.mkdtemp()                            # loaded from a file path cannot be reloaded
    shutil.copy(a.head, os.path.join(td, "em_head.py"))
    spec = importlib.util.spec_from_file_location("em_head", os.path.join(td, "em_head.py"))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    X3, y3, _, _ = toy(80, 120, 3)
    res = []
    for mod in (old, em):
        mm = mod.ExplicitMixture(X3, y3, K=4, sigma=1.0, tau=1.0, omega=None, seed=5)
        mm.init_screened(sweeps=10); mm.meanfield_multistart(0, n_starts=4); mm.fit(n_iter=20, S=64)
        res.append((mm.alpha.copy(), mm.mu.copy(), mm.v.copy(), mm.lw.copy()))
    diff = max(float(np.max(np.abs(u - w))) for u, w in zip(*res))
    ok["N3"] = diff == 0.0
    print(f"N3 learn_noise=False vs previous code: max |diff| {diff:.1e} -> {'pass' if ok['N3'] else 'FAIL'}")
    # N4
    rows = []
    for p in (200, 1000, 5000):
        for K, reps in ((1, (11, 12, 13)), (12, (11,))):
            for rep in reps:
                X4, y4, st, eff = toy(100, p, 1000 * p + rep)
                t0 = time.perf_counter()
                mm = em.ExplicitMixture(X4, y4, K=K, tau=1.0, omega=None, seed=rep, learn_noise=True)
                if K > 1:
                    mm.init_screened(sweeps=30)
                mm.meanfield_multistart(0)
                mm.fit(n_iter=300 if K > 1 else 200, S=256, coupled=K > 1)
                sel = set(np.flatnonzero((np.exp(mm.lw) @ mm.alpha) >= 0.5))
                ratio = mm.sigma_hat() / st
                rows.append(0.67 <= ratio <= 1.5)
                print(f"   p {p} K {K} rep {rep}: sigma_hat {mm.sigma_hat():.3f} true {st:.3f} ratio {ratio:.2f}; "
                      f"PIP>=0.5 {len(sel)} ({len(sel & set(eff.tolist()))} of 5 planted) "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
    ok["N4"] = all(rows)
    print(f"N4 sigma recovery in [0.67, 1.5] x true for all {len(rows)} fits -> {'pass' if ok['N4'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


if __name__ == "__main__":
    main()
