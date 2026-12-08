"""Plan sec. 50.60, option C stage 4, unit checks (i) for src/wrappers/explicit_mix.py.

U1  comp_L equals Li et al.'s component_costs (their clone, run not vendored) at random parameters.
U2  K = 1, damping 1: the sequential CAVI fixed point is stationary for L_1 (finite differences in alpha-logit, mu,
    log v, interior coordinates) and its objective equals the best of our CAVI and their strong_meanfield +/- 1e-6
    or is lower (reported).
U3  overlap-term gradient: for p = 2 (K = 3) and p = 3 (K = 2), the sampled d/dtheta E_{q_k}[phi_k] (alpha, mu, v)
    against finite differences of J integrated exactly (patterns enumerated, active coordinates on a grid):
    dJ/dtheta_kj = -pi_k d/dtheta E_{q_k}[phi_k]. Pass: every |difference| <= 4 Monte Carlo s.e. + 1e-4.
U4  end-to-end: p = 2, K = 3 fitted mixture; the exact-objective gradient (comp_L + exact J) at the end is small
    against the start (reported: ratio of gradient norms; pass <= 0.1).
U5  objective estimate: our L(Q) at a random mixture equals Li et al.'s solver.evaluate within 4 s.e.
Usage: stage4_unit.py [--amvi ~/Github/Kat-er-ina/adaptive-mixture-spike-slab/src]
"""
import argparse, os, sys
from itertools import product
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "wrappers"))
import explicit_mix as em                                  # noqa: E402


def toy(n, p, seed, rho=0.8):
    r = np.random.default_rng(seed)
    c = r.standard_normal(n)
    X = np.sqrt(rho) * c[:, None] + np.sqrt(1 - rho) * r.standard_normal((n, p))
    X = (X - X.mean(0)) / X.std(0)
    b = np.zeros(p); b[0] = 0.8
    y = X @ b + r.standard_normal(n)
    return X, y


def random_mix(m, seed):
    r = np.random.default_rng(seed)
    K, p = m.K, m.p
    m.alpha = r.uniform(0.15, 0.85, (K, p)); m.mu = r.normal(0, 0.7, (K, p)); m.v = r.uniform(0.05, 0.4, (K, p))
    lw = r.normal(0, 0.3, K); m.lw = lw - em._lse(lw, 0)


def exact_J(m, G):
    """J by enumerating inclusion patterns and integrating active coordinates on a grid (G points per dim)."""
    K, p = m.K, m.p
    if K == 1:
        return 0.0
    pi = np.exp(m.lw); a = m.alpha
    sd = np.sqrt(m.v)
    lo = (m.mu - 9 * sd).min(0); hi = (m.mu + 9 * sd).max(0)
    J = 0.0
    for pat in product([0, 1], repeat=p):
        A = [j for j in range(p) if pat[j]]
        I = [j for j in range(p) if not pat[j]]
        base = np.log1p(-a[:, I]).sum(1) + np.log(a[:, A]).sum(1)          # (K,)
        if not A:
            lq = base[None]                                                 # one point, weight 1
            wq = np.ones(1)
        else:
            axes = [np.linspace(lo[j], hi[j], G) for j in A]
            dx = np.prod([ax[1] - ax[0] for ax in axes])
            grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(A))
            lq = base[None] - 0.5 * sum(np.log(2 * np.pi * m.v[:, j])[None] + (grid[:, [i]] - m.mu[None, :, j]) ** 2
                                        / m.v[None, :, j] for i, j in enumerate(A))
            wq = np.full(len(grid), dx)
        lmix = em._lse(lq + m.lw[None], 1)
        for k in range(K):
            qk = np.exp(lq[:, k])
            J += pi[k] * np.sum(wq * qk * (lq[:, k] - lmix))
    return J


def get_params(m):
    return [m.alpha.copy(), m.mu.copy(), m.v.copy(), m.lw.copy()]


def set_params(m, P):
    m.alpha, m.mu, m.v, m.lw = [x.copy() for x in P]


def exact_obj(m, G):
    return float(np.exp(m.lw) @ m.comp_L() - exact_J(m, G))


def fd_grad_exact(m, G, h=1e-4):
    """Finite-difference gradient of the exact objective in (logit alpha, mu, log v, log weights)."""
    P0 = get_params(m); out = []
    for name in ("alpha", "mu", "v"):
        g = np.zeros((m.K, m.p))
        for k in range(m.K):
            for j in range(m.p):
                vals = []
                for s in (+1, -1):
                    set_params(m, P0)
                    if name == "alpha":
                        m.alpha[k, j] = em.expit(em._logit(P0[0][k, j]) + s * h)
                    elif name == "mu":
                        m.mu[k, j] = P0[1][k, j] + s * h
                    else:
                        m.v[k, j] = P0[2][k, j] * np.exp(s * h)
                    vals.append(exact_obj(m, G))
                g[k, j] = (vals[0] - vals[1]) / (2 * h)
        out.append(g)
    gw = np.zeros(m.K)
    for k in range(m.K):
        vals = []
        for s in (+1, -1):
            set_params(m, P0)
            lw = P0[3].copy(); lw[k] += s * h; m.lw = lw - em._lse(lw, 0)
            vals.append(exact_obj(m, G))
        gw[k] = (vals[0] - vals[1]) / (2 * h)
    set_params(m, P0)
    return out + [gw]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amvi", default=os.path.expanduser("~/Github/Kat-er-ina/adaptive-mixture-spike-slab/src"))
    a = ap.parse_args()
    sys.path.insert(0, a.amvi)
    from amvi._mixed_law import RegressionModel, Mixture, component_costs
    from amvi.solver import evaluate as li_evaluate
    from amvi.initialization import strong_meanfield
    ok = {}

    # U1
    X, y = toy(60, 6, 1)
    m = em.ExplicitMixture(X, y, K=4, sigma=1.0, tau=1.0, omega=0.3, seed=1)
    random_mix(m, 2)
    mod = RegressionModel(X, y, sigma=1.0, tau=1.0, omega=0.3)
    mix = Mixture(np.exp(m.lw), m.alpha, m.mu, m.v)
    d = np.max(np.abs(m.comp_L() - component_costs(mod, mix)))
    ok["U1"] = d < 1e-9
    print(f"U1 comp_L vs component_costs: max |diff| {d:.2e} -> {'pass' if ok['U1'] else 'FAIL'}")

    # U5 (same random mixture)
    ours, se = m.objective(S=65536)
    li = li_evaluate(mod, mix, power=16, seed=3)
    lval = float(li["objective"])
    ok["U5"] = abs(lval - ours) <= 4 * se + 1e-6
    print(f"U5 L(Q): ours {ours:.5f} +/- {se:.5f}; Li et al. evaluate {lval:.5f}; |diff| {abs(lval - ours):.5f}"
          f" -> {'pass' if ok['U5'] else 'FAIL'}")

    # U2
    X, y = toy(80, 8, 3)
    m1 = em.ExplicitMixture(X, y, K=1, sigma=1.0, tau=1.0, omega=0.3, seed=0)
    m1.alpha[:] = 0.3
    for _ in range(3000):
        A0 = m1.alpha.copy(); M0 = m1.mu.copy()
        m1.update_component(0, 0, 1.0, coupled=False)
        if max(np.max(np.abs(m1.alpha - A0)), np.max(np.abs(m1.mu - M0))) < 1e-13:
            break
    g = fd_grad_exact(m1, 1, h=1e-5)
    inter = (m1.alpha > 1e-6) & (m1.alpha < 1 - 1e-6)
    gmax = max(np.max(np.abs(g[0][inter])), np.max(np.abs(g[1])), np.max(np.abs(g[2])))
    ok["U2"] = gmax < 1e-5
    mod1 = RegressionModel(X, y, sigma=1.0, tau=1.0, omega=0.3)
    Lsmf = float(strong_meanfield(mod1, 0)[1]["objective"])
    print(f"U2 K=1 CAVI fixed point: max |grad| {gmax:.2e} -> {'pass' if ok['U2'] else 'FAIL'};"
          f" L ours {m1.comp_L()[0]:.6f}, Li et al. best MF {Lsmf:.6f}")

    # U3
    for (p, K, G, seed) in ((2, 3, 1500, 5), (3, 2, 220, 6)):
        X, y = toy(50, p, seed)
        m = em.ExplicitMixture(X, y, K=K, sigma=1.0, tau=1.0, omega=0.4, seed=seed)
        random_mix(m, seed + 10)
        pi = np.exp(m.lw)
        P0 = get_params(m); h = 1e-4; worst = 0.0; rows = []
        for k in range(K):
            # sampled d/dtheta E_{q_k} phi_k with many draws, in batches for the s.e.
            reps = []
            for b in range(8):
                Phi0, EP1, EP1d, EP1dd, _ = m.overlap_terms(k, 200000)
                reps.append(np.stack([EP1 - Phi0, m.alpha[k] * EP1d, 0.5 * m.alpha[k] * EP1dd]))
            reps = np.array(reps); est = reps.mean(0); se = reps.std(0, ddof=1) / np.sqrt(len(reps))
            for j in range(p):
                for i, name in enumerate(("alpha", "mu", "v")):
                    vals = []
                    for s in (+1, -1):
                        set_params(m, P0)
                        if name == "alpha":
                            m.alpha[k, j] = P0[0][k, j] + s * h
                        elif name == "mu":
                            m.mu[k, j] = P0[1][k, j] + s * h
                        else:
                            m.v[k, j] = P0[2][k, j] + s * h
                        vals.append(exact_J(m, G))
                    fd = (vals[0] - vals[1]) / (2 * h)
                    pred = -pi[k] * est[i, j]
                    tol = 4 * pi[k] * se[i, j] + 1e-4
                    rows.append((k, j, name, fd, pred, abs(fd - pred) <= tol))
                    worst = max(worst, abs(fd - pred) / tol)
            set_params(m, P0)
        okp = all(r[-1] for r in rows)
        ok[f"U3_p{p}"] = okp
        print(f"U3 p={p} K={K}: {sum(r[-1] for r in rows)}/{len(rows)} within tolerance (worst |diff|/tol {worst:.2f})"
              f" -> {'pass' if okp else 'FAIL'}")
        for r in rows[:6]:
            print(f"   k{r[0]} j{r[1]} {r[2]:5s} fd {r[3]:+.5f} sampled {r[4]:+.5f}")

    # U4
    X, y = toy(50, 2, 7, rho=0.95)
    m = em.ExplicitMixture(X, y, K=3, sigma=1.0, tau=1.0, omega=0.4, seed=7)
    m.init_screened(sweeps=20, seeds=np.array([0, 1, 0]))
    m.mu[2] += 0.3
    g0 = fd_grad_exact(m, 900)
    n0 = np.sqrt(sum((x ** 2).sum() for x in g0))
    o0 = exact_obj(m, 900)
    m.fit(n_iter=400, S=4096, rho0=0.5, decay=40.0)
    g1 = fd_grad_exact(m, 900)
    n1 = np.sqrt(sum((x ** 2).sum() for x in g1))
    o1 = exact_obj(m, 900)
    ok["U4"] = n1 / n0 <= 0.1
    print(f"U4 end-to-end p=2 K=3: exact objective {o0:.5f} -> {o1:.5f}; gradient norm {n0:.4f} -> {n1:.4f}"
          f" (ratio {n1 / n0:.3f}) -> {'pass' if ok['U4'] else 'FAIL'}")
    print("   weights", np.round(np.exp(m.lw), 3), "alpha", np.round(m.alpha, 3).tolist())
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


if __name__ == "__main__":
    main()
