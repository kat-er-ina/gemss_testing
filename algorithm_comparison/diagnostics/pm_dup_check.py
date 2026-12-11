"""Plan sec. 50.77 checks for the penalty on identical supports (explicit_mix dup_penalty).

D1  dup_penalty 0 reproduces the previous code (explicit_mix at --head) bit for bit: Gaussian fixed sigma, Gaussian
    learned noise, logistic (alpha, mu, v, weights after a coupled fit).
D2  dup_shift(k) equals (1 / pi_k) times a central finite difference of lambda * dup_collision() in alpha_kj, for every
    k and j of a fitted toy mixture: max relative error < 1e-6.
D3  numba and Python engines agree after one coupled sweep with lambda 10: max |diff| < 1e-10.
D4  on a toy fit, lambda 10 gives a lower final collision probability than lambda 0.
Usage: pm_dup_check.py --head <path to the previous explicit_mix.py>
"""
import argparse, copy, importlib.util, os, shutil, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "wrappers"))
sys.path.insert(0, HERE)
import explicit_mix as em                                  # noqa: E402
from pm_noise_check import toy                             # noqa: E402


def fitted(mod, X, y, K, seed, n_iter=20, **kw):
    mm = mod.ExplicitMixture(X, y, K=K, tau=1.0, omega=None, seed=seed, **kw)
    mm.init_screened(sweeps=10); mm.meanfield_multistart(0, n_starts=4); mm.fit(n_iter=n_iter, S=64)
    return mm


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--head", required=True); a = ap.parse_args()
    ok = {}
    td = tempfile.mkdtemp(); shutil.copy(a.head, os.path.join(td, "em_head.py"))
    spec = importlib.util.spec_from_file_location("em_head", os.path.join(td, "em_head.py"))
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    X, y, _, _ = toy(80, 120, 3)
    yb = (y > 0).astype(float)
    diffs = []
    for lab, yy, kw in (("gaussian", y, {}), ("learned noise", y, dict(learn_noise=True)),
                        ("logistic", yb, dict(lik="logistic"))):
        r0 = fitted(old, X, yy, 4, 5, **kw); r1 = fitted(em, X, yy, 4, 5, dup_penalty=0.0, **kw)
        d = max(float(np.max(np.abs(getattr(r0, f) - getattr(r1, f)))) for f in ("alpha", "mu", "v", "lw"))
        diffs.append(d); print(f"   D1 {lab}: max |diff| {d:.1e}")
    ok["D1"] = max(diffs) == 0.0
    print(f"D1 penalty off vs previous code -> {'pass' if ok['D1'] else 'FAIL'}")
    # D2
    m = fitted(em, X, y, 4, 7, n_iter=40)
    m.alpha = np.clip(m.alpha, 0.02, 0.98)                 # interior point for finite differences
    m.alpha[1] = np.clip(m.alpha[0] + 0.01 * np.random.default_rng(1).normal(size=m.p), 0.02, 0.98)   # a near-copy
    m.dup_penalty = 10.0
    pi = np.exp(m.lw); eps = 1e-6; worst = 0.0
    for k in range(m.K):
        g = m.dup_shift(k)
        for j in range(m.p):
            a0 = m.alpha[k, j]
            m.alpha[k, j] = a0 + eps; fp = m.dup_collision()
            m.alpha[k, j] = a0 - eps; fm = m.dup_collision()
            m.alpha[k, j] = a0
            fd = 10.0 * (fp - fm) / (2 * eps) / pi[k]
            worst = max(worst, abs(g[j] - fd) / max(abs(fd), 1e-8))
    ok["D2"] = worst < 1e-6
    print(f"D2 logit shift vs finite differences: max relative error {worst:.1e} (collision {m.dup_collision():.3e}) -> "
          f"{'pass' if ok['D2'] else 'FAIL'}")
    # D3
    outs = []
    for eng in ("numba", "python"):
        mm = copy.deepcopy(m); mm.engine = eng
        if eng == "numba":
            mm.XF = np.asfortranarray(mm.X)
        mm.rng = np.random.default_rng(3)
        mm.update_component(1, 64, 0.5, coupled=True)
        outs.append((mm.alpha[1].copy(), mm.mu[1].copy(), mm.v[1].copy()))
    d = max(float(np.max(np.abs(u - w))) for u, w in zip(*outs))
    ok["D3"] = d < 1e-10
    print(f"D3 numba vs python, one coupled sweep with lambda 10: max |diff| {d:.1e} -> {'pass' if ok['D3'] else 'FAIL'}")
    # D4
    c = []
    for lam in (0.0, 10.0):
        mm = fitted(em, X, y, 6, 11, n_iter=150, dup_penalty=lam)
        c.append(mm.dup_collision())
    ok["D4"] = c[1] < c[0]
    print(f"D4 final collision probability: lambda 0 {c[0]:.3e}, lambda 10 {c[1]:.3e} -> {'pass' if ok['D4'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


if __name__ == "__main__":
    main()
