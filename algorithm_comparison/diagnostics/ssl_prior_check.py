"""Plan sec. 50.48: checks of the spike-and-slab LASSO prior (src/wrappers/ssl_prior.py).
  1. closed-form gradient and Hessian diagonal = autograd of log_prob (float64; z near 0, at the spike scale, large)
  2. away from 0 (|z| >> eps) log_prob = the unsmoothed SSL log density up to O(lam eps)
  3. the crossover: equal-weight slab and spike densities are equal there
  4. short fits through F3 joint (ngvi) and decoupled (ngvi_dec), logistic and Gaussian, run with finite ELBO
Usage: ssl_prior_check.py
"""
import math, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
from src.wrappers.ssl_prior import SSLPrior                          # noqa: E402
from src.wrappers.weightfix_gemss import WeightFixGEMSSWrapper      # noqa: E402

torch.manual_seed(0)
ok = True


def check(name, err, tol):
    global ok
    good = bool(err <= tol); ok &= good
    print(f"  [{'ok' if good else 'FAIL'}] {name}: {err:.2e} (tol {tol:.0e})")


for lam0, lam1 in ((47.1, 1.0), (141.4, 0.1)):
    P = SSLPrior(50, lam0, lam1, 10 / 50)
    z = torch.cat([torch.randn(4, 50, dtype=torch.float64) * s for s in (P.eps, 1 / lam0, 0.3, 3.0)]).requires_grad_(True)
    lp = P.log_prob(z)
    g_auto, = torch.autograd.grad(lp.sum(), z, create_graph=True)
    H_auto = torch.stack([torch.autograd.grad(g_auto[:, j].sum(), z, retain_graph=True)[0][:, j] for j in range(50)], 1)
    lp2, g, H = P.terms(z.detach())
    check(f"lam0 {lam0} lam1 {lam1}: log p terms vs log_prob", (lp2 - lp.detach()).abs().max().item(), 1e-12)
    check(f"lam0 {lam0} lam1 {lam1}: gradient vs autograd", ((g - g_auto.detach()).abs() / (1 + g.abs())).max().item(), 1e-10)
    fin = torch.isfinite(H_auto.detach())           # autograd's 2nd derivative of logaddexp overflows at |z| ~ 6 when the
    rel = (H - H_auto.detach()).abs() / (1 + H.abs())   # two densities differ by ~e^800; there use finite differences
    check(f"lam0 {lam0} lam1 {lam1}: Hessian diagonal vs autograd ({int((~fin).sum())} non-finite reference entries "
          f"excluded)", rel[fin].max().item(), 1e-8)
    zd = z.detach(); hh = 1e-6 * (1 + zd.abs())
    H_fd = (P.terms(zd + hh)[1] - P.terms(zd - hh)[1]) / (2 * hh)
    check(f"lam0 {lam0} lam1 {lam1}: Hessian diagonal vs finite differences of the gradient (all entries)",
          ((H - H_fd).abs() / (1 + H.abs())).max().item(), 1e-5)
    check(f"lam0 {lam0} lam1 {lam1}: closed-form terms finite everywhere", float(not torch.isfinite(H).all()), 0.0)
    # 2. unsmoothed density away from 0
    zz = torch.linspace(0.5, 5.0, 50, dtype=torch.float64)[None]
    th = P.theta
    exact = torch.logaddexp(math.log(th) + math.log(lam1 / 2) - lam1 * zz.abs(),
                            math.log(1 - th) + math.log(lam0 / 2) - lam0 * zz.abs()).sum(-1)
    check(f"lam0 {lam0}: smoothed vs unsmoothed log p for |z| in [0.5, 5], per coordinate",
          ((P.log_prob(zz) - exact).abs() / 50).item(), 2 * lam1 * P.eps + 1e-9)
    # 3. crossover
    c = P.crossover()
    check(f"lam0 {lam0}: equal-weight densities equal at the crossover {c:.4f}",
          abs(math.log(lam1 / 2) - lam1 * c - (math.log(lam0 / 2) - lam0 * c)), 1e-12)

# 4. short fits
rng = np.random.default_rng(0)
X = rng.normal(size=(60, 30)); b = np.zeros(30); b[:3] = [1.5, -1.0, 0.8]
for task in ("classification", "regression"):
    eta = X @ b
    y = (rng.random(60) < 1 / (1 + np.exp(-eta))).astype(float) if task == "classification" else eta + 0.1 * rng.normal(size=60)
    for est, opts in (("ngvi", {}), ("ngvi_dec", dict(strat_draws=16))):
        torch.manual_seed(1)
        w = WeightFixGEMSSWrapper(task, est, n_components=4, sparsity=3, prior="ss", var_slab=32.0, var_spike=0.03,
                                  weight_slab=0.1, weight_spike=0.9, n_iter=300, batch_size=16, lr=0.01,
                                  estimator_opts=dict(opts, step_rule="invL"), ssl_prior=dict(lam0=47.1, lam1=1.0))
        sols = w.fit(X, y)
        fin = bool(np.isfinite(w.elbo_)) and bool(np.isfinite(w.mu_).all())
        sup = sorted({j for s in sols.values() for j in s["support"]})
        good = fin; ok &= good
        print(f"  [{'ok' if good else 'FAIL'}] fit {task} {est} with SSL: ELBO {w.elbo_:.1f}, prior "
              f"{type(w.mu_).__name__}, features in supports {sup[:8]}{'...' if len(sup) > 8 else ''}")
print("ALL OK" if ok else "SOME CHECKS FAILED")
