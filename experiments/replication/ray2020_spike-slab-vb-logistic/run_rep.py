"""Replication runs for ray2020_spike-slab-vb-logistic (see CLAIM.md, ASSUMPTIONS.md).

Per data set (test t, replicate r; seed = 50056 + r + 9973 t, A6):
  data   X_ij ~ N(0, sd_t^2) (n 250, p 500), theta0 per test (Table 2 caption), Y ~ Bernoulli(Psi(X theta0)), no intercept
  R      the package's start (A1: cv.glmnet ridge lambda.min for mu, LASSO lambda.1se for gamma, order by |mu|), then
         sparsevb::svb.fit Laplace and Gaussian slabs from that start with alpha = beta = 1, prior_scale = 1 (arms
         pkg_lap, pkg_gauss; = the package's default run with the paper's a0 = b0 = lambda = 1)
  ours   from the same start: ours_jac (Algorithm 1 as printed, R1a, printed constant: the AS-PUBLISHED run),
         ours_seq (R1b, the package's order), ours_jac_der (D1, derived constant: "with our change"), ours_gauss (A8),
         ours_jac_ent (A2 alternative: entropy-only stopping), and for test 0, r < 50, ours_mimic (R1b + the
         package's feature-0 skip: claim CA1)
Rows: one per (test, replicate, arm) with TPR, FDR (gamma > 0.5), l2 of gamma*mu, MSPE, interval coverage / length for
zero and non-zero coefficients (A5), iterations, seconds; CA1 columns on ours_mimic rows.
Usage: run_rep.py --tests 0 1 2 3 --reps 0 .. 199 --out x.csv [--rscript Rscript] [--no-r (Python arms only, start = 0)]
"""
import argparse, math, os, subprocess, sys, tempfile, time
import numpy as np, pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import svb_logistic as svb                                   # noqa: E402

N, P, BASE = 250, 500, 50056
TESTS = {0: dict(sd=1.0, s=2, val=2.0), 1: dict(sd=0.25, s=5, val=4.0), 2: dict(sd=2.0, s=10, val=6.0),
         3: dict(sd=0.5, s=15, val="unif")}

R_SCRIPT = r"""
a <- commandArgs(TRUE); X <- as.matrix(read.csv(a[1], header = FALSE)); Y <- scan(a[2], quiet = TRUE); o <- a[3]
suppressMessages({library(glmnet); library(sparsevb)}); set.seed(as.integer(a[4]))
n <- nrow(X); p <- ncol(X)
cv0 <- cv.glmnet(X, Y, family = "binomial", intercept = FALSE, alpha = 0)
mu0 <- as.numeric(coef(cv0, s = "lambda.min"))[2:(p + 1)]
ord <- order(abs(mu0), decreasing = TRUE) - 1                 # 0-based, as svb.fit's default path passes it
cv1 <- cv.glmnet(X, Y, family = "binomial", intercept = FALSE, alpha = 1)
nz <- which(coef(cv1, s = "lambda.1se")[-1] != 0); g0 <- rep(length(nz) / p, p); g0[nz] <- 1
w <- function(v, f) writeLines(format(v, digits = 15), file.path(o, f))
w(mu0, "mu0.txt"); w(g0, "g0.txt"); w(ord, "ord.txt")
for (sl in c("laplace", "gaussian")) {
  t0 <- proc.time()[3]
  f <- svb.fit(X, Y, family = "logistic", slab = sl, mu = mu0, sigma = rep(1, p), gamma = g0, alpha = 1, beta = 1,
               prior_scale = 1, update_order = ord)
  w(f$mu, paste0(sl, "_mu.txt")); w(f$sigma, paste0(sl, "_sigma.txt")); w(f$gamma, paste0(sl, "_gamma.txt"))
  w(proc.time()[3] - t0, paste0(sl, "_secs.txt"))
}
"""


def make_data(t, r):
    rng = np.random.default_rng(BASE + r + 9973 * t)
    c = TESTS[t]
    X = rng.normal(0.0, c["sd"], (N, P))
    th = np.zeros(P)
    th[:c["s"]] = rng.uniform(-2.0, 2.0, c["s"]) if c["val"] == "unif" else c["val"]
    Y = (rng.random(N) < 1.0 / (1.0 + np.exp(-(X @ th)))).astype(float)
    return X, Y, th


def run_r(X, Y, seed, rscript):
    with tempfile.TemporaryDirectory() as td:
        np.savetxt(os.path.join(td, "X.csv"), X, delimiter=",", fmt="%.17g")
        np.savetxt(os.path.join(td, "Y.txt"), Y, fmt="%.0f")
        open(os.path.join(td, "run.R"), "w").write(R_SCRIPT)
        r = subprocess.run([rscript, os.path.join(td, "run.R"), os.path.join(td, "X.csv"), os.path.join(td, "Y.txt"),
                            td, str(seed)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        rd = lambda f: np.array([float(v) for v in open(os.path.join(td, f)).read().split()])
        out = dict(mu0=rd("mu0.txt"), g0=rd("g0.txt"), ord=rd("ord.txt").astype(int))
        for sl in ("laplace", "gaussian"):
            out[sl] = dict(mu=rd(f"{sl}_mu.txt"), sigma=rd(f"{sl}_sigma.txt"), gamma=rd(f"{sl}_gamma.txt"),
                           secs=float(rd(f"{sl}_secs.txt")[0]))
        return out


def shortest_interval(g, mu, s, level=0.95):
    """A5: shortest connected interval with spike-and-slab mass >= level. Returns (lo, hi)."""
    if 1 - g >= level:
        return 0.0, 0.0
    best = (math.inf, 0.0, 0.0)
    if g >= level:                                          # a Gaussian interval (may or may not contain 0)
        z = norm.ppf(0.5 + 0.5 * level / g)
        best = min(best, (2 * z * s, mu - z * s, mu + z * s))
    M = (level - (1 - g)) / g                               # intervals containing 0
    z = norm.ppf(0.5 + 0.5 * M)
    lo, hi = mu - z * s, mu + z * s
    if lo <= 0.0 <= hi:
        best = min(best, (hi - lo, lo, hi))
    else:
        q0 = norm.cdf(-mu / s)                               # mass of the Gaussian below 0
        if mu > 0 and q0 + M <= 1:
            b = mu + s * norm.ppf(q0 + M)
            best = min(best, (b, 0.0, b))
        elif mu < 0 and q0 - M >= 0:
            a = mu + s * norm.ppf(q0 - M)
            best = min(best, (-a, a, 0.0))
    return best[1], best[2]


def metrics(X, th, mu, sigma, gamma):
    sel = gamma > 0.5
    true = th != 0
    tp = int((sel & true).sum()); fp = int((sel & ~true).sum())
    thh = gamma * mu
    l2 = float(np.linalg.norm(thh - th))
    mspe = float(np.sqrt(np.mean((1 / (1 + np.exp(-(X @ thh))) - 1 / (1 + np.exp(-(X @ th)))) ** 2)))
    cov, length = np.zeros(len(th)), np.zeros(len(th))
    for j in range(len(th)):
        lo, hi = shortest_interval(gamma[j], mu[j], max(abs(sigma[j]), 1e-12))     # |sigma| (audit 2026-12-08)
        cov[j] = float(lo <= th[j] <= hi); length[j] = hi - lo
    return dict(tpr=tp / max(true.sum(), 1), fdr=fp / (tp + fp) if tp + fp else 0.0, l2=l2, mspe=mspe,
                n_sel=int(sel.sum()), cov_nz=float(cov[true].mean()), len_nz=float(length[true].mean()),
                cov_z=float(cov[~true].mean()), len_z=float(length[~true].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", type=int, nargs="+", default=[0])
    ap.add_argument("--reps", type=int, nargs="+", required=True)
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--no-r", dest="no_r", action="store_true")
    ap.add_argument("--second", action="store_true", help="second run after the audit (converged readings, q(w))")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for t in a.tests:
        for r in a.reps:
            X, Y, th = make_data(t, r)
            seed = BASE + r + 9973 * t
            if a.no_r:
                R = dict(mu0=np.zeros(P), g0=np.full(P, 0.5), ord=np.arange(P))
            else:
                R = run_r(X, Y, seed, a.rscript)
                for sl, arm in (("laplace", "pkg_lap"), ("gaussian", "pkg_gauss")):
                    f = R[sl]
                    rows.append(dict(test=t, rep=r, seed=seed, arm=arm, n_iter=np.nan, secs=f["secs"],
                                     **metrics(X, th, f["mu"], f["sigma"], f["gamma"])))
            if a.second:                                    # second run (after the audit, 2026-12-08): converged
                cv = dict(stop="entropy", eta_init="start")
                arms = [("ours_jac", dict(slab="laplace", mode="jacobi", **cv)),
                        ("ours_jac_new", dict(slab="laplace", mode="jacobi", jac_gamma="new", **cv)),
                        ("ours_seq", dict(slab="laplace", mode="seq", **cv)),
                        ("ours_gauss", dict(slab="gaussian", mode="seq", **cv)),
                        ("ours_seq_der", dict(slab="laplace", mode="seq", const="derived", **cv)),
                        ("ours_seq_qw", dict(slab="laplace", mode="seq", w_mode="vb", **cv)),
                        ("ours_jac_qw", dict(slab="laplace", mode="jacobi", w_mode="vb", **cv)),
                        ("ours_gauss_qw", dict(slab="gaussian", mode="seq", w_mode="vb", **cv))]
            else:
                arms = [("ours_jac", dict(slab="laplace", mode="jacobi")),
                        ("ours_seq", dict(slab="laplace", mode="seq")),
                        ("ours_jac_der", dict(slab="laplace", mode="jacobi", const="derived")),
                        ("ours_gauss", dict(slab="gaussian", mode="seq")),
                        ("ours_jac_ent", dict(slab="laplace", mode="jacobi", stop="entropy"))]
                if t == 0 and r < 50:
                    arms.append(("ours_mimic", dict(slab="laplace", mode="seq", skip_first=True)))
            for arm, kw in arms:
                t0 = time.perf_counter()
                f = svb.fit(X, Y, R["mu0"], np.ones(P), R["g0"], R["ord"], **kw)
                row = dict(test=t, rep=r, seed=seed, arm=arm, n_iter=f["n_iter"], secs=time.perf_counter() - t0,
                           hit_cap=f.get("hit_cap"), elbo=f.get("elbo"),
                           **metrics(X, th, f["mu"], f["sigma"], f["gamma"]))
                if arm == "ours_mimic" and not a.no_r:      # CA1 against pkg_lap (same data, start and order)
                    pk = R["laplace"]
                    sel_o, sel_p = f["gamma"] > 0.5, pk["gamma"] > 0.5
                    both = sel_o & sel_p
                    row.update(ca_max_dgamma=float(np.max(np.abs(f["gamma"] - pk["gamma"]))),
                               ca_same_sel=bool((sel_o == sel_p).all()),
                               ca_max_rel_mu=float(np.max(np.abs(f["mu"][both] - pk["mu"][both])
                                                          / np.maximum(np.abs(pk["mu"][both]), 1e-12))) if both.any() else 0.0)
                rows.append(row)
            print(f"  test {t} rep {r}: " + "; ".join(f"{x['arm']} fdr {x['fdr']:.2f} l2 {x['l2']:.2f}"
                                                       for x in rows if x["test"] == t and x["rep"] == r), flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
