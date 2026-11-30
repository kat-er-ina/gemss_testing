"""Plan sec. 50.18: checks for the per-component latent noise and spike width (WeightFixRunner latent=...).
1. sss_scaled_terms (closed form, per-draw spike / slab s.d.) vs autograd of an independent implementation of the
   normalised structured spike-and-slab estimator, same supports: log p, d/dz, Hessian diagonal in z, and the full
   gradient and Hessian in (log s, log v).
2. Its z-derivatives equal RegressionTarget._prior_terms (gemss's estimator) at fixed widths, and log p differs only
   by a constant (the normalisation).
3. WeightFixRunner.lat_terms (widths fixed / prop / free) vs autograd of an independent implementation of the full
   model log p(y, z, u[, w]): gradient and Hessian diagonal over the extended latent.
4. --smoke: prior_rq1.py --latent fixed|prop|free, short runs.
Usage: latent_scales_check.py [--smoke OUTDIR]
"""
import math, os, subprocess, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from gemss.feature_selection.models import StructuredSpikeAndSlabPrior          # noqa: E402
from gemss.feature_selection.inference import BayesianFeatureSelector           # noqa: E402
from src.wrappers.weightfix_gemss import sss_scaled_terms, RegressionTarget, make_runner   # noqa: E402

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
for width in ["fixed", "prop", "free"]:
    sel = BayesianFeatureSelector(n_features=p, n_components=3, X=X, y=y, prior="sss", sss_sparsity=D, var_slab=32.0,
                                  var_spike=0.03, batch_size=6, n_iter=10)
    r = make_runner(sel, "ngvi", step_rule="invL", latent=dict(width=width))
    r.target.X, r.target.y = r.target.X.double(), r.target.y.double()
    r.target.colsq = (r.target.X ** 2).sum(0)
    d = r.lat["d"]
    x = torch.cat([torch.randn(B, p) * 0.5, torch.randn(B, 1) * 0.5 + 0.2] + ([torch.log(torch.full((B, 1), 0.05))
                                                                              + 0.3 * torch.randn(B, 1)] if d == 2 else []), 1)
    lp, gp, Hp, _ = r.lat_terms(x, sup)
    Xt, yt = r.target.X, r.target.y

    def full(q):
        zq, u = q[:, :p], q[:, p]
        if width == "prop":
            s_, v_ = math.log(0.03) + 0.5 * u, math.log(32.0) + 0.5 * u
        else:
            s_ = q[:, p + 1] if width == "free" else torch.full_like(u, math.log(0.03))
            v_ = torch.full_like(u, math.log(32.0))
        sig2 = u.exp()
        lik = (-0.5 * L2P - 0.5 * u[:, None] - 0.5 * (yt[None] - zq @ Xt.T) ** 2 / sig2[:, None]).sum(-1)
        out = sss_ref(zq, s_, v_, sup) + lik - 0.5 * (u / 3.0) ** 2
        if width == "free":
            out = out - 0.5 * ((q[:, p + 1] - math.log(0.1)) / 2.0) ** 2
        return out
    xx = x.clone().requires_grad_(True)
    ga, Ha = hess_diag(full, xx)
    print(f" width {width}:")
    report("log p", lp, full(x)); report("gradient", gp, ga); report("Hessian diag", Hp, Ha)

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
