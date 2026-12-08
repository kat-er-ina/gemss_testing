"""Diagnostic runs for ray2020_spike-slab-vb-logistic (PREDICTION_empirical-prior.md, PREDICTION_sigma-sign.md).
Test 0 data sets as in run_rep.py. Per data set: the package start (as run_rep), then
  pkg_lap_b11     the package, alpha = beta = 1 (as in the replication run), its returned sigma recorded
  pkg_lap_emp     the package with its own default Beta(s_hat, p - s_hat) (LASSO lambda.1se), lambda = 1
  ours_jac_emp    ours as published (Jacobi) with a0 = s_hat, b0 = p - s_hat
  ours_seq_emp    ours sequential with the same prior
  ours_free       ours package-matching (seq, feature-0 skip) with sigma unconstrained: CA vs pkg_lap_b11
  ours_mimic_emp  (--ca-emp) ours package-matching with the empirical prior: CA vs pkg_lap_emp (PREDICTION_ca-empirical)
Usage: diag_rep.py --reps 0 .. 199 --free-reps 50 --out x.csv [--rscript Rscript] [--ca-emp]
"""
import argparse, os, subprocess, sys, tempfile, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import svb_logistic as svb                                   # noqa: E402
from run_rep import make_data, metrics, P, BASE             # noqa: E402

R = r"""
a <- commandArgs(TRUE); X <- as.matrix(read.csv(a[1], header = FALSE)); Y <- scan(a[2], quiet = TRUE); o <- a[3]
suppressMessages({library(glmnet); library(sparsevb)}); set.seed(as.integer(a[4]))
n <- nrow(X); p <- ncol(X)
cv0 <- cv.glmnet(X, Y, family = "binomial", intercept = FALSE, alpha = 0)
mu0 <- as.numeric(coef(cv0, s = "lambda.min"))[2:(p + 1)]
ord <- order(abs(mu0), decreasing = TRUE) - 1
cv1 <- cv.glmnet(X, Y, family = "binomial", intercept = FALSE, alpha = 1)
nz <- which(coef(cv1, s = "lambda.1se")[-1] != 0); sh <- length(nz); g0 <- rep(sh / p, p); g0[nz] <- 1
w <- function(v, f) writeLines(format(v, digits = 15), file.path(o, f))
w(mu0, "mu0.txt"); w(g0, "g0.txt"); w(ord, "ord.txt"); w(sh, "shat.txt")
for (cfg in list(list("b11", 1, 1), list("emp", max(sh, 1e-3), p - sh))) {
  f <- svb.fit(X, Y, family = "logistic", slab = "laplace", mu = mu0, sigma = rep(1, p), gamma = g0,
               alpha = cfg[[2]], beta = cfg[[3]], prior_scale = 1, update_order = ord)
  w(f$mu, paste0(cfg[[1]], "_mu.txt")); w(f$sigma, paste0(cfg[[1]], "_sigma.txt")); w(f$gamma, paste0(cfg[[1]], "_gamma.txt"))
}
"""


def run_r(X, Y, seed, rscript):
    with tempfile.TemporaryDirectory() as td:
        np.savetxt(os.path.join(td, "X.csv"), X, delimiter=",", fmt="%.17g")
        np.savetxt(os.path.join(td, "Y.txt"), Y, fmt="%.0f")
        open(os.path.join(td, "r.R"), "w").write(R)
        r = subprocess.run([rscript, os.path.join(td, "r.R"), os.path.join(td, "X.csv"), os.path.join(td, "Y.txt"), td,
                            str(seed)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        rd = lambda f: np.array([float(v) for v in open(os.path.join(td, f)).read().split()])
        return {k: rd(k + ".txt") for k in ("mu0", "g0", "ord", "shat", "b11_mu", "b11_sigma", "b11_gamma",
                                            "emp_mu", "emp_sigma", "emp_gamma")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, nargs="+", required=True)
    ap.add_argument("--free-reps", dest="free_reps", type=int, default=50)
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--ca-emp", dest="ca_emp", action="store_true", help="PREDICTION_ca-empirical.md: only the CA arm")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for r in a.reps:
        X, Y, th = make_data(0, r)
        seed = BASE + r
        Rr = run_r(X, Y, seed, a.rscript)
        sh = float(Rr["shat"][0]); a0, b0 = max(sh, 1e-3), P - sh
        order = Rr["ord"].astype(int)
        for arm, k in (("pkg_lap_b11", "b11"), ("pkg_lap_emp", "emp")):
            s = Rr[f"{k}_sigma"]; g = Rr[f"{k}_gamma"]
            rows.append(dict(rep=r, arm=arm, shat=sh, neg_sigma_all=float((s < 0).mean()),
                             neg_sigma_sel=float((s[g > 0.5] < 0).mean()) if (g > 0.5).any() else 0.0,
                             **metrics(X, th, Rr[f"{k}_mu"], np.abs(s), g)))
        arms = [("ours_jac_emp", dict(mode="jacobi", a0=a0, b0=b0)), ("ours_seq_emp", dict(mode="seq", a0=a0, b0=b0))]
        if r < a.free_reps:
            arms.append(("ours_free", dict(mode="seq", skip_first=True, sigma_free=True)))
        if a.ca_emp and r < a.free_reps:                    # PREDICTION_ca-empirical.md
            arms = [("ours_mimic_emp", dict(mode="seq", skip_first=True, a0=a0, b0=b0))]
        for arm, kw in arms:
            t0 = time.perf_counter()
            f = svb.fit(X, Y, Rr["mu0"], np.ones(P), Rr["g0"], order, **kw)
            row = dict(rep=r, arm=arm, shat=sh, n_iter=f["n_iter"], secs=time.perf_counter() - t0,
                       neg_sigma_all=float((f["sigma"] < 0).mean()),
                       neg_sigma_sel=float((f["sigma"][f["gamma"] > 0.5] < 0).mean()) if (f["gamma"] > 0.5).any() else 0.0,
                       **metrics(X, th, f["mu"], np.abs(f["sigma"]), f["gamma"]))
            if arm in ("ours_free", "ours_mimic_emp"):
                pg, pm = (Rr["b11_gamma"], Rr["b11_mu"]) if arm == "ours_free" else (Rr["emp_gamma"], Rr["emp_mu"])
                so, sp = f["gamma"] > 0.5, pg > 0.5
                both = so & sp
                row.update(ca_max_dgamma=float(np.max(np.abs(f["gamma"] - pg))), ca_same_sel=bool((so == sp).all()),
                           ca_max_rel_mu=float(np.max(np.abs(f["mu"][both] - pm[both]) / np.maximum(np.abs(pm[both]), 1e-12)))
                           if both.any() else 0.0)
            rows.append(row)
        print(f"  rep {r}: shat {sh:g}; " + "; ".join(f"{x['arm']} fdr {x['fdr']:.2f} l2 {x['l2']:.2f} neg {x['neg_sigma_sel']:.2f}"
                                                    for x in rows if x["rep"] == r), flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
