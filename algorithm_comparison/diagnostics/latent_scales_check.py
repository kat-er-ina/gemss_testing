"""Plan sec. 50.18: checks for the per-component latent noise and spike width (WeightFixRunner latent=...).
1. sss_scaled_terms (closed form, per-draw spike / slab s.d.) vs autograd of an independent implementation of the
   normalised structured spike-and-slab estimator, same supports: log p, d/dz, Hessian diagonal in z, and the full
   gradient and Hessian in (log s, log v).
2. Its z-derivatives equal RegressionTarget._prior_terms (gemss's estimator) at fixed widths, and log p differs only
   by a constant (the normalisation).
3. WeightFixRunner.lat_terms (widths fixed / prop / free / ratio, noise learned or fixed) vs autograd of an independent
   implementation of the full model log p(y, z, [u], [w]): gradient and Hessian diagonal over the extended latent.
   Then (sec. 50.24) shared scales: K = 1 shared bit-identical to per-component; K = 3 shared scales stay identical.
   3c (sec. 50.30): the logistic target (Bernoulli likelihood, sigma fixed at 1), widths ratio / free: lat_terms vs
   autograd; a learned noise on a logistic target is refused.
4. --optim [T]: the optimiser (widths fixed / prop / free / ratio; ratio also with the noise fixed; ratio on the
   logistic target, sec. 50.30). K = 1, WeightFixRunner's ngvi updates vs reparameterisation-gradient VI (Adam) on the
   same ELBO, same start; Polyak-averaged optima must agree (0.25 posterior s.d. per coefficient, 0.1 on the log scales).
5. --smoke: prior_rq1.py --latent fixed|prop|free, short runs.
Usage: latent_scales_check.py [--optim [T]] [--smoke OUTDIR]
"""
import math, os, subprocess, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from gemss.feature_selection.models import StructuredSpikeAndSlabPrior          # noqa: E402
from gemss.feature_selection.inference import BayesianFeatureSelector           # noqa: E402
from src.wrappers.weightfix_gemss import sss_scaled_terms, RegressionTarget, make_runner   # noqa: E402
from src.wrappers.logistic_gemss import LogisticBayesianFeatureSelector                    # noqa: E402

torch.set_default_dtype(torch.float64)
L2P = math.log(2 * math.pi)
ok = True


def report(name, got, ref, tol=1e-8):
    global ok
    err = float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
    ok &= err < tol
    print(f"  {name:28s} rel. err {err:.1e} {'OK' if err < tol else 'FAIL'}")


def sss_ref(z, ls, ll, sup):
    """Independent: log mean_S exp(sum_j log N(z_j; 0, (s or v)^2)), S over the given supports."""
    p = z.shape[-1]
    m = torch.zeros(sup.shape[0], p); m.scatter_(1, sup, 1.0)
    s, v = ls.exp()[:, None, None], ll.exp()[:, None, None]
    ln = lambda sd: -0.5 * (z[:, None, :] / sd) ** 2 - torch.log(sd) - 0.5 * L2P
    a = (m[None] * ln(v) + (1 - m[None]) * ln(s)).sum(-1)
    return torch.logsumexp(a, -1) - math.log(sup.shape[0])


def hess_diag(f, x):
    g, = torch.autograd.grad(f(x).sum(), x, create_graph=True)
    return g, torch.stack([torch.autograd.grad(g[:, j].sum(), x, retain_graph=True)[0][:, j] for j in range(x.shape[1])], 1)


torch.manual_seed(0)
p, D, B = 40, 4, 6
P = StructuredSpikeAndSlabPrior(p, D, var_slab=32.0, var_spike=0.1)
sup = torch.topk(torch.rand(100, p), k=D, dim=1).indices
z = torch.randn(B, p) * torch.tensor([0.02, 0.1, 1.0, 5.0]).repeat(p // 4)
ls, ll = torch.log(torch.tensor([0.03, 0.1, 0.3, 0.05, 0.1, 0.02])), torch.log(torch.tensor([32.0, 10.0, 32.0, 50.0, 5.0, 32.0]))

print("1. sss_scaled_terms vs autograd")
lp, gz, Hz, g_s, g_l, H_ss, H_ll, H_sl = sss_scaled_terms(z, ls, ll, P, sup)
report("log p", lp, sss_ref(z, ls, ll, sup))
zz = z.clone().requires_grad_(True)
ga, Ha = hess_diag(lambda q: sss_ref(q, ls, ll, sup), zz)
report("d/dz", gz, ga); report("Hessian diag z", Hz, Ha)
th = torch.stack([ls, ll], 1).requires_grad_(True)
f = lambda t: sss_ref(z, t[:, 0], t[:, 1], sup)
gt, = torch.autograd.grad(f(th).sum(), th, create_graph=True)
Ht = [torch.autograd.grad(gt[:, i].sum(), th, retain_graph=True)[0] for i in range(2)]
report("d/dlog s, d/dlog v", torch.stack([g_s, g_l], 1), gt)
report("Hessian (log s, log v)", torch.stack([H_ss, H_sl, H_sl, H_ll], 1),
       torch.stack([Ht[0][:, 0], Ht[0][:, 1], Ht[1][:, 0], Ht[1][:, 1]], 1))

print("2. fixed widths: z-derivatives equal gemss's estimator, log p up to a constant")
t = RegressionTarget.__new__(RegressionTarget); t.prior = P
torch.manual_seed(5); lp0, g0, H0 = t._prior_terms(z)
torch.manual_seed(5)
lp1, g1, H1, *_ = sss_scaled_terms(z, torch.full((B,), math.log(0.1)), torch.full((B,), math.log(32.0)), P)
report("d/dz", g1, g0); report("Hessian diag z", H1, H0)
c = lp1 - lp0
print(f"  log p offset constant across draws: spread {float(c.max() - c.min()):.1e}")
ok &= float(c.max() - c.min()) < 1e-8

print("3. lat_terms vs autograd of the full model")
n = 30
X = np.random.default_rng(1).normal(size=(n, p)); y = X[:, :D] @ np.array([2.0, -1.0, 0.5, 1.5]) + 0.3 * np.random.default_rng(2).normal(size=n)
COMBOS = [("fixed", "learn"), ("prop", "learn"), ("free", "learn"), ("ratio", "learn"), ("free", "fixed"), ("ratio", "fixed")]
for width, noise in COMBOS:
    sel = BayesianFeatureSelector(n_features=p, n_components=3, X=X, y=y, prior="sss", sss_sparsity=D, var_slab=32.0,
                                  var_spike=0.03, batch_size=6, n_iter=10)
    r = make_runner(sel, "ngvi", step_rule="invL", latent=dict(width=width, noise=noise))
    r.target.X, r.target.y = r.target.X.double(), r.target.y.double()
    r.target.colsq = (r.target.X ** 2).sum(0)
    hw = width in ("free", "ratio")
    x = torch.cat([torch.randn(B, p) * 0.5] + ([torch.randn(B, 1) * 0.5 + 0.2] if noise == "learn" else [])
                  + ([torch.log(torch.full((B, 1), 0.05)) + 0.3 * torch.randn(B, 1)] if hw else []), 1)
    assert x.shape[1] == p + r.lat["d"]
    lp, gp, Hp, _ = r.lat_terms(x, sup)
    Xt, yt = r.target.X, r.target.y

    def full(q):
        zq, col = q[:, :p], p
        if noise == "learn":
            u = q[:, col]; col += 1
        else:
            u = torch.zeros(q.shape[0])                      # noise_start 1
        w = q[:, col] if hw else None
        if width == "prop":
            s_, v_ = math.log(0.03) + 0.5 * u, math.log(32.0) + 0.5 * u
        elif width == "ratio":
            s_, v_ = w + 0.5 * u, math.log(32.0) + 0.5 * u
        elif width == "free":
            s_, v_ = w, torch.full_like(u, math.log(32.0))
        else:
            s_, v_ = torch.full_like(u, math.log(0.03)), torch.full_like(u, math.log(32.0))
        lik = (-0.5 * L2P - 0.5 * u[:, None] - 0.5 * (yt[None] - zq @ Xt.T) ** 2 / u.exp()[:, None]).sum(-1)
        out = sss_ref(zq, s_, v_, sup) + lik
        if noise == "learn":
            out = out - 0.5 * (u / 3.0) ** 2
        if hw:
            out = out - 0.5 * ((w - math.log(0.1)) / 2.0) ** 2
        return out
    xx = x.clone().requires_grad_(True)
    ga, Ha = hess_diag(full, xx)
    print(f" width {width}, noise {noise}:")
    report("log p", lp, full(x)); report("gradient", gp, ga); report("Hessian diag", Hp, Ha)

print("3c. logistic target (sec. 50.30): lat_terms vs autograd, sigma fixed at 1")
yb = (X[:, :D] @ np.array([2.0, -1.0, 0.5, 1.5]) + 0.5 * np.random.default_rng(6).normal(size=n) > 0).astype(float)
for width in ["ratio", "free"]:
    sel = LogisticBayesianFeatureSelector(n_features=p, n_components=3, X=X, y=yb, prior="sss", sss_sparsity=D,
                                          var_slab=32.0, var_spike=0.03, batch_size=6, n_iter=10)
    r = make_runner(sel, "ngvi", step_rule="invL", latent=dict(width=width, noise="fixed"))
    assert type(r.target).__name__ == "LogisticTarget"
    r.target.X, r.target.y = r.target.X.double(), r.target.y.double()
    r.target.colsq = (r.target.X ** 2).sum(0)
    x = torch.cat([torch.randn(B, p) * 0.5, torch.log(torch.full((B, 1), 0.05)) + 0.3 * torch.randn(B, 1)], 1)
    lp, gp, Hp, _ = r.lat_terms(x, sup)
    Xt, yt = r.target.X, r.target.y

    def full_b(q):
        zq, w = q[:, :p], q[:, p]
        lg = zq @ Xt.T
        lik = (yt[None] * lg - torch.nn.functional.softplus(lg)).sum(-1)
        return sss_ref(zq, w, torch.full_like(w, math.log(32.0)), sup) + lik - 0.5 * ((w - math.log(0.1)) / 2.0) ** 2
    xx = x.clone().requires_grad_(True)
    ga, Ha = hess_diag(full_b, xx)
    print(f" width {width}, noise fixed, logistic:")
    report("log p", lp, full_b(x)); report("gradient", gp, ga); report("Hessian diag", Hp, Ha)
try:
    make_runner(LogisticBayesianFeatureSelector(n_features=p, n_components=3, X=X, y=yb, prior="sss", sss_sparsity=D,
                                                var_slab=32.0, var_spike=0.03, batch_size=6, n_iter=10),
                "ngvi", step_rule="invL", latent=dict(width="ratio", noise="learn"))
    print("  learned noise on a logistic target: NOT refused  FAIL"); ok = False
except ValueError:
    print("  learned noise on a logistic target: refused  OK")

print("5. shared scales (one factor for all components)")
torch.set_default_dtype(torch.float32)
Xs = np.random.default_rng(3).normal(size=(60, 30)); ys = Xs[:, :3] @ np.array([1.5, -1.0, 2.0]) + 0.4 * np.random.default_rng(4).normal(size=60)


def run_lat(K, shared, steps=300, width="ratio", noise="learn"):
    torch.manual_seed(11)
    sl = BayesianFeatureSelector(n_features=30, n_components=K, X=Xs, y=ys, prior="sss", sss_sparsity=3, var_slab=32.0,
                                 var_spike=0.03, batch_size=16, n_iter=steps)
    rr = make_runner(sl, "ngvi", step_rule="invL", latent=dict(width=width, noise=noise, shared=shared))
    rr.run(steps)
    return rr
a1, b1 = run_lat(1, False), run_lat(1, True)
same = bool(torch.equal(a1.mu, b1.mu) and torch.equal(a1.prec, b1.prec))
ok &= same
print(f"  K = 1: shared == per-component, bit-identical: {same}")
for width, noise in [("ratio", "learn"), ("ratio", "fixed"), ("prop", "learn")]:
    c3, d3 = run_lat(3, True, width=width, noise=noise), run_lat(3, False, width=width, noise=noise)
    th_s, th_p = c3.mu[:, 30:], d3.mu[:, 30:]
    spread_s = float((th_s - th_s[:1]).abs().max()); spread_p = float((th_p - th_p[:1]).abs().max())
    good = spread_s == 0.0 and float((c3.prec[:, 30:] - c3.prec[:1, 30:]).abs().max()) == 0.0 and spread_p > 0
    ok &= good
    print(f"  K = 3, {width}/{noise}: shared scales identical across components (spread {spread_s:.1e}); "
          f"per-component spread {spread_p:.3f}  {'OK' if good else 'FAIL'}")
torch.set_default_dtype(torch.float64)

if "--optim" in sys.argv:
    # 4. The optimiser: one component (K = 1), the ngvi updates of WeightFixRunner vs an independent optimiser of the same
    # ELBO (reparameterisation gradients, Adam, q = N(m, diag exp(2 rho)) over the extended latent, log p by autograd
    # through lat_terms). Both started at the same point; iterates averaged over the last quarter (Polyak). Agreement
    # required on every coordinate within 0.25 posterior s.d., and on log sigma^2 (and log s) within 0.1.
    print("4. ngvi vs reparameterisation-gradient VI (Adam), K = 1")
    torch.set_default_dtype(torch.float32)
    n, p, D = 80, 20, 3
    g = np.random.default_rng(7)
    X = g.normal(size=(n, p)); y = X[:, :D] @ np.array([2.0, -1.5, 1.0]) + 0.5 * g.normal(size=n)
    T = int(sys.argv[sys.argv.index("--optim") + 1]) if len(sys.argv) > sys.argv.index("--optim") + 1 and \
        sys.argv[sys.argv.index("--optim") + 1].isdigit() else 8000
    # logistic case (sec. 50.30): labels from a noisier response (s.d. 3), so they are not nearly separable. With the
    # response above (noise 0.5) the posterior is flat along the separating direction: Adam has not converged at 8000
    # steps (ngvi's ELBO is higher), and both agree at 32000 (scratch diagnosis, 2026-12-03).
    ylog = X[:, :D] @ np.array([2.0, -1.5, 1.0]) + 3.0 * np.random.default_rng(8).normal(size=n)
    yb = (ylog > np.median(ylog)).astype(float)
    for width, noise, tau, cls in [("fixed", "learn", 0.1, False), ("prop", "learn", 0.1, False),
                                   ("free", "learn", 0.1, False), ("ratio", "learn", 0.1, False),
                                   ("ratio", "fixed", 0.1, False), ("ratio", "fixed", 0.1, True)]:
        torch.manual_seed(1)
        Sel = LogisticBayesianFeatureSelector if cls else BayesianFeatureSelector
        sel = Sel(n_features=p, n_components=1, X=X, y=yb if cls else y, prior="sss", sss_sparsity=D,
                  var_slab=32.0, var_spike=tau, batch_size=16, n_iter=T)
        r = make_runner(sel, "ngvi", step_rule="invL", latent=dict(width=width, noise=noise))
        m0, v0 = r.mu[0].clone(), (1.0 / r.prec[0]).clone()
        acc, cnt = torch.zeros_like(m0), 0
        for t in range(T):
            r.run(1)
            if t >= 3 * T // 4:
                acc += r.mu[0]; cnt += 1
        m_ng, sd_ng = acc / cnt, (1.0 / r.prec[0]).sqrt()
        torch.manual_seed(2)
        m = m0.clone().requires_grad_(True); rho = (0.5 * torch.log(v0)).clone().requires_grad_(True)
        opt = torch.optim.Adam([m, rho], lr=0.01)
        sch = torch.optim.lr_scheduler.MultiStepLR(opt, [T // 2, 3 * T // 4], 0.3)
        acc2, cnt2 = torch.zeros_like(m0), 0
        for t in range(T):
            x = m + torch.randn(32, m.shape[0]) * rho.exp()
            lp, *_ = r.lat_terms(x)
            obj = lp.mean() + rho.sum()
            opt.zero_grad(); (-obj).backward(); opt.step(); sch.step()
            if t >= 3 * T // 4:
                acc2 += m.detach(); cnt2 += 1
        m_ad, sd_ad = acc2 / cnt2, rho.detach().exp()
        dz = ((m_ng - m_ad).abs() / torch.maximum(sd_ng, sd_ad))[:p]
        dth = (m_ng - m_ad).abs()[p:]
        good = bool(dz.max() < 0.25 and dth.max() < 0.1)
        ok &= good
        th = lambda v: " ".join(f"{float(q):.3f}" for q in v[p:])
        print(f"  {width:5s}/{noise:5s}{' logistic' if cls else ''}: theta ngvi [{th(m_ng)}] adam [{th(m_ad)}] ([log sigma^2] [log s or r]); max |dz|/sd "
              f"{float(dz.max()):.3f}, max |dtheta| {float(dth.max()):.3f}; sd ratio ngvi/adam theta "
              f"[{' '.join(f'{float(a / b):.2f}' for a, b in zip(sd_ng[p:], sd_ad[p:]))}]  {'OK' if good else 'FAIL'}")

print("ALL OK" if ok else "SOME CHECKS FAILED")
if "--smoke" in sys.argv:
    out = sys.argv[sys.argv.index("--smoke") + 1]
    for width in ["fixed", "prop", "free"]:
        cmd = [sys.executable, os.path.join(HERE, "prior_rq1.py"), "--generator", "distinct", "--var-spike", "0.03",
               "--latent", width, "--n-iter", "300", "--seeds", "1", "--out", os.path.join(out, f"smoke_{width}.csv")]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.join(HERE, ".."))
        print(width, "OK" if r.returncode == 0 else "FAIL", (r.stdout.strip().splitlines() or [""])[-1][:160],
              r.stderr[-600:] if r.returncode else "")
sys.exit(0 if ok else 1)
