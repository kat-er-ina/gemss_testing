"""Plan sec. 50.53: checks of the non-local (MOM) spike-and-slab prior (src/wrappers/nonlocal_prior.py).
  1. closed-form gradient and Hessian diagonal = autograd of log_prob where autograd is finite, and = finite differences
     of the gradient everywhere; terms finite everywhere (incl. z = 0)
  2. the MOM slab integrates to 1 (numerical quadrature) and the crossover equates the equal-weight densities
  3. short fits through F3 joint (ngvi) and decoupled (ngvi_dec), logistic and Gaussian, run with finite ELBO
Usage: nonlocal_prior_check.py
"""
import math, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
from src.wrappers.nonlocal_prior import MOMSpikeSlabPrior          # noqa: E402
from src.wrappers.weightfix_gemss import WeightFixGEMSSWrapper      # noqa: E402

torch.manual_seed(0)
ok = True


def check(name, err, tol):
    global ok
    good = bool(err <= tol); ok &= good
    print(f"  [{'ok' if good else 'FAIL'}] {name}: {err:.2e} (tol {tol:.0e})")


for s, tau in ((0.03, 0.5), (0.03, 1.0), (0.01, 1.0)):
    P = MOMSpikeSlabPrior(50, s, tau, 10 / 50)
    z = torch.cat([torch.randn(4, 50, dtype=torch.float64) * c for c in (P.eps, s, 0.3, 3.0)])
    z[0, :5] = 0.0
    zr = z.clone().requires_grad_(True)
    lp = P.log_prob(zr)
    g_auto, = torch.autograd.grad(lp.sum(), zr, create_graph=True)
    H_auto = torch.stack([torch.autograd.grad(g_auto[:, j].sum(), zr, retain_graph=True)[0][:, j] for j in range(50)], 1)
    lp2, g, H = P.terms(z)
    check(f"s {s} tau {tau}: log p terms vs log_prob", (lp2 - lp.detach()).abs().max().item(), 1e-12)
    check(f"s {s} tau {tau}: gradient vs autograd", ((g - g_auto.detach()).abs() / (1 + g.abs())).max().item(), 1e-9)
    fin = torch.isfinite(H_auto.detach())
    check(f"s {s} tau {tau}: Hessian vs autograd ({int((~fin).sum())} non-finite reference entries excluded)",
          ((H - H_auto.detach()).abs() / (1 + H.abs()))[fin].max().item(), 1e-8)
    hh = 1e-6 * (P.eps + z.abs())
    H_fd = (P.terms(z + hh)[1] - P.terms(z - hh)[1]) / (2 * hh)
    check(f"s {s} tau {tau}: Hessian vs finite differences of the gradient (all entries)",
          ((H - H_fd).abs() / (1 + H.abs())).max().item(), 1e-4)
    check(f"s {s} tau {tau}: terms finite everywhere (incl. z = 0)",
          float(not (torch.isfinite(lp2).all() and torch.isfinite(g).all() and torch.isfinite(H).all())), 0.0)
    zz = np.linspace(-12 * tau, 12 * tau, 400001)
    mom = zz ** 2 / tau ** 2 * np.exp(-zz ** 2 / (2 * tau ** 2)) / (tau * math.sqrt(2 * math.pi))
    check(f"tau {tau}: MOM slab integrates to 1", abs(np.trapezoid(mom, zz) - 1.0), 1e-6)
    c = P.crossover()
    l1 = 2 * math.log(c) - 3 * math.log(tau) - c ** 2 / (2 * tau ** 2)
    l0 = -math.log(s) - c ** 2 / (2 * s ** 2)
    check(f"s {s} tau {tau}: equal-weight densities equal at the crossover {c:.4f}", abs(l1 - l0), 1e-9)

rng = np.random.default_rng(0)
X = rng.normal(size=(60, 30)); b = np.zeros(30); b[:3] = [1.5, -1.0, 0.8]
for task in ("classification", "regression"):
    eta = X @ b
    y = (rng.random(60) < 1 / (1 + np.exp(-eta))).astype(float) if task == "classification" else eta + 0.1 * rng.normal(size=60)
    for est, opts in (("ngvi", {}), ("ngvi_dec", dict(strat_draws=16))):
        torch.manual_seed(1)
        w = WeightFixGEMSSWrapper(task, est, n_components=4, sparsity=3, prior="ss", var_slab=32.0, var_spike=0.03,
                                  weight_slab=0.1, weight_spike=0.9, n_iter=300, batch_size=16, lr=0.01,
                                  estimator_opts=dict(opts, step_rule="invL"), mom_prior=dict(s=0.03, tau=1.0))
        sols = w.fit(X, y)
        fin = bool(np.isfinite(w.elbo_)) and bool(np.isfinite(w.mu_).all())
        sup = sorted({j for s_ in sols.values() for j in s_["support"]})
        ok &= fin
        print(f"  [{'ok' if fin else 'FAIL'}] fit {task} {est} with MOM: ELBO {w.elbo_:.1f}, features in supports "
              f"{sup[:8]}{'...' if len(sup) > 8 else ''}")
print("ALL OK" if ok else "SOME CHECKS FAILED")
