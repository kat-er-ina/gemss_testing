"""Plan sec. 50.64 unit checks for the logistic path and q(omega) of explicit_mix (GEMSS-pm).

U7   closed-form E_{q_k} of the bounded loss equals its Monte Carlo value (4 s.e.).
U8   the bound holds pointwise: bounded loss >= exact negative log-likelihood at every draw.
U9   K = 1, frozen common xi, learned q(omega): the CAVI fixed point is stationary in logit alpha, mu, log v and in
     log a, log b of q(omega) (finite differences of the exact objective; max |grad| < 1e-5).
U10  weighted exact enumeration (stage4_refs.exact_quad, beta-binomial) equals grid quadrature at p = 2 (|diff| < 1e-5).
U11  importance-sampling log Z_S equals grid quadrature for |S| = 1, 2 (|diff| <= 4 s.e. + 1e-3).
(U1-U5, the Gaussian path, are rerun with stage4_unit.py.)
"""
import os, sys
import numpy as np
from scipy.special import betaln

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "wrappers")); sys.path.insert(0, HERE)
import explicit_mix as em                                  # noqa: E402
import stage4_refs as rf                                   # noqa: E402


def toy_logit(n, p, seed, strength=1.5):
    r = np.random.default_rng(seed)
    c = r.standard_normal(n)
    X = np.sqrt(0.6) * c[:, None] + np.sqrt(0.4) * r.standard_normal((n, p))
    X = (X - X.mean(0)) / X.std(0)
    b = np.zeros(p); b[0] = strength; b[-1] = -strength
    y = (r.random(n) < 1 / (1 + np.exp(-X @ b))).astype(float)
    return X, y


def main():
    ok = {}
    X, y = toy_logit(60, 5, 1)
    m = em.ExplicitMixture(X, y, K=3, tau=1.0, omega=None, seed=1, lik="logistic")
    r = np.random.default_rng(2)
    m.alpha = r.uniform(0.2, 0.8, (3, 5)); m.mu = r.normal(0, 1, (3, 5)); m.v = r.uniform(0.05, 0.5, (3, 5))
    m.xi = r.uniform(0.3, 3.0, (3, 60))
    for k in range(3):
        m._set_quad(k)
    # U7, U8
    k = 1; N = 400000
    g, beta = m.sample(k, N)
    a = (g * beta) @ X.T
    bnd = 0.5 * (m.W[k][None] * (m.t[k][None] - a) ** 2).sum(1) + m.cst[k]
    tru = np.logaddexp(0.0, -m.s[None] * a).sum(1)
    Eell = m.comp_L()[k] - m.comp_KL()[k]
    se = bnd.std() / np.sqrt(N)
    ok["U7"] = abs(bnd.mean() - Eell) <= 4 * se
    print(f"U7 E bounded loss: closed form {Eell:.5f}, MC {bnd.mean():.5f} +/- {se:.5f} -> {'pass' if ok['U7'] else 'FAIL'}")
    ok["U8"] = bool(np.all(bnd >= tru - 1e-9))
    print(f"U8 bound >= exact nll at all {N} draws: min gap {np.min(bnd - tru):.2e} -> {'pass' if ok['U8'] else 'FAIL'}")

    # U9
    xi0 = np.full(60, 1.3)
    m1 = em.ExplicitMixture(X, y, K=1, tau=1.0, omega=None, seed=0, lik="logistic", xi_frozen=xi0)
    for _ in range(5000):
        A0 = m1.alpha.copy(); M0 = m1.mu.copy(); a0_ = m1.a
        m1.update_component(0, 0, 1.0, coupled=False); m1.update_omega()
        if max(np.max(np.abs(m1.alpha - A0)), np.max(np.abs(m1.mu - M0)), abs(m1.a - a0_)) < 1e-14:
            break
    obj = lambda: float(m1.comp_L()[0] + m1.kl_omega())
    h = 1e-5; grads = []
    P0 = (m1.alpha.copy(), m1.mu.copy(), m1.v.copy(), m1.a, m1.b)
    def reset():
        m1.alpha, m1.mu, m1.v = P0[0].copy(), P0[1].copy(), P0[2].copy(); m1.a, m1.b = P0[3], P0[4]
    for j in range(5):
        for name in ("alpha", "mu", "v"):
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
            if name == "alpha" and not (1e-6 < P0[0][0, j] < 1 - 1e-6):
                continue
            grads.append((vals[0] - vals[1]) / (2 * h))
    for name in ("a", "b"):
        vals = []
        for sg in (1, -1):
            reset()
            setattr(m1, name, getattr(m1, name) * np.exp(sg * h)); vals.append(obj())
        grads.append((vals[0] - vals[1]) / (2 * h))
    reset()
    gmax = float(np.max(np.abs(grads)))
    ok["U9"] = gmax < 1e-5
    print(f"U9 K=1 frozen xi + q(omega) stationary: max |grad| {gmax:.2e} (q(omega) = Beta({m1.a:.3f}, {m1.b:.3f}))"
          f" -> {'pass' if ok['U9'] else 'FAIL'}")

    # U10: weighted enumeration vs grid at p = 2
    X2, y2 = toy_logit(40, 2, 3)
    xi = np.full(40, 0.9); lam = em.ExplicitMixture.jj_lam(xi)
    W = 2 * lam; t = (2 * y2 - 1) / (4 * lam)
    cst = float(np.sum(np.logaddexp(0.0, -xi) + xi / 2 - lam * xi ** 2 - 1 / (16 * lam)))
    ref = rf.exact_quad(X2, W, t, cst, 1.0, ("betabin", 1.0, 1.0))
    G = 1201; ax = np.linspace(-8, 8, G); dx = ax[1] - ax[0]
    def ell(B):                                               # B (m, 2)
        a = B @ X2.T
        return 0.5 * (W[None] * (t[None] - a) ** 2).sum(1) + cst
    lnorm = lambda b: -0.5 * b ** 2 - 0.5 * np.log(2 * np.pi)
    terms = []
    terms.append(-ell(np.zeros((1, 2)))[0] + betaln(1, 3) - betaln(1, 1))
    for j in range(2):
        B = np.zeros((G, 2)); B[:, j] = ax
        terms.append(rf._lse(-ell(B) + lnorm(ax)) + np.log(dx) + betaln(2, 2) - betaln(1, 1))
    gx, gy = np.meshgrid(ax, ax, indexing="ij")
    B = np.stack([gx.ravel(), gy.ravel()], 1)
    terms.append(rf._lse(-ell(B) + lnorm(B[:, 0]) + lnorm(B[:, 1])) + 2 * np.log(dx) + betaln(3, 1) - betaln(1, 1))
    lz_grid = rf._lse(np.array(terms))
    ok["U10"] = abs(lz_grid - ref["logZ"]) < 1e-5
    print(f"U10 weighted enumeration log Z {ref['logZ']:.7f} vs grid {lz_grid:.7f} -> {'pass' if ok['U10'] else 'FAIL'}")

    # U11: IS log Z_S vs grid for |S| = 1, 2
    rng = np.random.default_rng(4); res = []
    for idx in ([0], [1], [0, 1]):
        v, e, es = rf.logZ_support_is(X2, y2, np.array(idx), 1.0, 2000, rng)
        sg = 2 * y2 - 1
        if len(idx) == 1:
            a = ax[:, None] * X2[:, idx[0]][None]
            lg = rf._lse(-np.logaddexp(0.0, -sg[None] * a).sum(1) + lnorm(ax)) + np.log(dx)
        else:
            a = B @ X2.T
            lg = rf._lse(-np.logaddexp(0.0, -sg[None] * a).sum(1) + lnorm(B[:, 0]) + lnorm(B[:, 1])) + 2 * np.log(dx)
        res.append(abs(v - lg) <= 4 * e + 1e-3)
        print(f"   S={idx}: IS {v:.5f} +/- {e:.5f} (ESS {es:.0f}) vs grid {lg:.5f}")
    ok["U11"] = all(res)
    print(f"U11 IS vs grid -> {'pass' if ok['U11'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


if __name__ == "__main__":
    main()
