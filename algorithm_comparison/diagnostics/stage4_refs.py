"""Reference posteriors for plan sec. 50.64 (GEMSS-pm classification check).

exact_quad   exact enumeration of all 2^p supports for a quadratic likelihood 0.5 sum_i W_i (t_i - x_i' beta)^2 + cst
             (the logistic bound with a common frozen xi), Gaussian slab N(0, tau^2), support prior fixed-omega
             Bernoulli or beta-binomial B(a0 + |S|, b0 + p - |S|) / B(a0, b0) (omega ~ Beta(a0, b0) integrated out).
is_logistic  the exact logistic posterior: per support, importance sampling from a multivariate t (nu = 4) at the
             Laplace mode (Newton), M draws; returns log Z, support log-probabilities, PIPs, the per-support s.e. of
             log Z_S and effective sample sizes.
log Z convention: log of the integral of exp(-ell) against the prior, ell = the (bounded or exact) negative
log-likelihood, so KL(Q || posterior) = L(Q) + log Z for explicit_mix's objective.
"""
from itertools import product
import numpy as np
from scipy.special import betaln, gammaln


def _lse(a):
    m = np.max(a)
    return m + np.log(np.sum(np.exp(a - m)))


def support_logprior(s, p, prior):
    if prior[0] == "fixed":
        w = prior[1]
        return s * np.log(w) + (p - s) * np.log1p(-w)
    a0, b0 = prior[1], prior[2]
    return betaln(a0 + s, b0 + p - s) - betaln(a0, b0)


def exact_quad(X, W, t, cst, tau, prior):
    n, p = X.shape
    G = X.T @ (W[:, None] * X); hh = X.T @ (W * t); yy = float(t @ (W * t))
    masks = np.array(list(product([0, 1], repeat=p)), int)
    lm = np.empty(len(masks))
    for i, mk in enumerate(masks):
        idx = np.flatnonzero(mk); s = len(idx)
        lz = -0.5 * yy - cst
        if s:
            A = G[np.ix_(idx, idx)] + np.eye(s) / tau ** 2
            Lc = np.linalg.cholesky(A)
            u = np.linalg.solve(Lc, hh[idx])
            lz += -np.log(np.diag(Lc)).sum() - s * np.log(tau) + 0.5 * u @ u
        lm[i] = lz + support_logprior(s, p, prior)
    logZ = float(_lse(lm)); lp = lm - logZ
    return dict(logZ=logZ, logprob=lp, masks=masks, pip=np.exp(lp) @ masks, size=float(np.exp(lp) @ masks.sum(1)))


def _laplace(Xs, sgn, tau, iters=50):
    b = np.zeros(Xs.shape[1])
    for _ in range(iters):
        a = Xs @ b
        pr = 1 / (1 + np.exp(sgn * a))                          # sigma(-s a)
        g = Xs.T @ (sgn * pr) - b / tau ** 2
        w = pr * (1 - pr)
        H = Xs.T @ (w[:, None] * Xs) + np.eye(len(b)) / tau ** 2
        step = np.linalg.solve(H, g)
        b = b + step
        if np.max(np.abs(step)) < 1e-10:
            break
    a = Xs @ b; pr = 1 / (1 + np.exp(sgn * a))
    H = Xs.T @ ((pr * (1 - pr))[:, None] * Xs) + np.eye(len(b)) / tau ** 2
    return b, H


def logZ_support_is(X, y, idx, tau, M, rng, nu=4.0):
    """log of the integral of prod_i sigma(s_i x_iS' beta) N(beta; 0, tau^2 I) d beta over beta_S: (value, s.e., ESS)."""
    sgn = 2 * y - 1
    n = len(y); s = len(idx)
    if s == 0:
        return -n * np.log(2.0), 0.0, float(M)
    Xs = X[:, idx]
    mode, H = _laplace(Xs, sgn, tau)
    L = np.linalg.cholesky(np.linalg.inv(H))
    z = rng.standard_normal((M, s)); u = rng.chisquare(nu, M)
    b = mode + (z / np.sqrt(u / nu)[:, None]) @ L.T
    # log density of the multivariate t proposal
    dev = np.linalg.solve(L, (b - mode).T).T
    q = (dev ** 2).sum(1)
    lg = (gammaln((nu + s) / 2) - gammaln(nu / 2) - 0.5 * s * np.log(nu * np.pi) - np.log(np.diag(L)).sum()
          - 0.5 * (nu + s) * np.log1p(q / nu))
    ll = -np.logaddexp(0.0, -sgn[None] * (b @ Xs.T)).sum(1)
    lpr = -0.5 * (b ** 2).sum(1) / tau ** 2 - 0.5 * s * np.log(2 * np.pi * tau ** 2)
    lw = ll + lpr - lg
    m = lw.max(); w = np.exp(lw - m)
    val = m + np.log(w.mean())
    se = float(w.std() / (np.sqrt(M) * w.mean()))
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    return float(val), se, ess


def is_logistic(X, y, tau, prior, M=2000, seed=0):
    n, p = X.shape
    rng = np.random.default_rng(seed)
    masks = np.array(list(product([0, 1], repeat=p)), int)
    lm = np.empty(len(masks)); se = np.empty(len(masks)); ess = np.empty(len(masks))
    for i, mk in enumerate(masks):
        idx = np.flatnonzero(mk)
        v, e, es = logZ_support_is(X, y, idx, tau, M, rng)
        lm[i] = v + support_logprior(len(idx), p, prior); se[i] = e; ess[i] = es
    logZ = float(_lse(lm)); lp = lm - logZ
    pr = np.exp(lp)
    return dict(logZ=logZ, logprob=lp, masks=masks, pip=pr @ masks, size=float(pr @ masks.sum(1)),
                logZ_se=float(np.sqrt((pr ** 2 * se ** 2).sum())),
                min_ess_massive=float(ess[pr > 1e-3].min()), se_S=se, ess_S=ess)


def block_from_support(ref, B):
    pats = np.array(list(product([0, 1], repeat=len(B))))
    code = ref["masks"][:, B] @ (2 ** np.arange(len(B))[::-1])
    out = np.zeros(len(pats))
    np.add.at(out, code, np.exp(ref["logprob"]))
    return out
