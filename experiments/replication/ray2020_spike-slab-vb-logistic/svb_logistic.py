"""Our implementation of Ray, Szabo & Clara (NeurIPS 2020): mean-field spike-and-slab VB for logistic regression
(no intercept), written from the paper's eqs. (9)-(13) (p. 6-7) and the readings in ASSUMPTIONS.md. Nothing is copied
from the authors' package; its behaviour (order, start, convergence test) is mirrored where ASSUMPTIONS.md says so.

Variational family: theta_j ~ gamma_j N(mu_j, sigma_j^2) + (1 - gamma_j) delta_0.  Prior: (1 - w) delta_0 + w g,
w ~ Beta(a0, b0), slab g = Laplace(lam) (density lam/2 e^{-lam |x|}) or N(0, lam^2) ('gaussian', lam = s.d.).
Jaakkola-Jordan quantities: h_i = tanh(eta_i / 2) / (4 eta_i), eta_i^2 = E (x_i' theta)^2 (eq. 13).
Per coordinate j, with the running prediction r = X m excluding j (m = gamma * mu):
    c_sq = sum_i h_i x_ij^2,   c_lin = 2 sum_i h_i x_ij r_i - sum_i (y_i - 1/2) x_ij
  Laplace: (mu_j, sigma_j) = argmin f, f(mu, s) = (lam erf(mu / (sqrt2 s)) + c_lin) mu + c_sq (mu^2 + s^2) - log s
           + s lam sqrt(2/pi) exp(-mu^2 / (2 s^2))                                              (eq. 11 + sigma terms)
           logit gamma_j = log(a0 / b0) + log lam + 1/2 [+ log sqrt(pi/2) if const='derived'] - f_min    (eq. 12)
  Gaussian: sigma_j^2 = 1 / (2 c_sq + 1 / lam^2), mu_j = -sigma_j^2 c_lin,
           logit gamma_j = log(a0 / b0) - log lam + log sigma_j + mu_j^2 / (2 sigma_j^2)
Modes: 'jacobi' (Algorithm 1 as printed: every (mu_j, sigma_j) minimised on the objective built from the iteration's
start values, then all gamma by eq. 12, then m and X m) or 'seq' (Gauss-Seidel in the given order, gamma_j right after
(mu_j, sigma_j), the running prediction updated after each j; eta once per sweep).
Stopping (A2): max change of the binary entropy (log2) of gamma <= tol, or (after 5 iterations) a rise of the bound
(stop='package'); stop='entropy' drops the bound-rise test (A2 alternative, ASSUMPTIONS.md).
"""
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, digamma

SQ2PI = math.sqrt(2.0 / math.pi)
LOG_SQRT_PI_2 = 0.5 * math.log(math.pi / 2.0)


def entropy2(g):
    g = np.asarray(g, float)
    out = np.zeros_like(g)
    m = (g > 1e-10) & (g < 1 - 1e-10)
    out[m] = -(g[m] * np.log2(g[m]) + (1 - g[m]) * np.log2(1 - g[m]))
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -32.0, 32.0)))


def lap_obj(x, c_sq, c_lin, lam):
    mu, s = x
    if abs(s) < 1e-300:                                     # only reachable with sigma_free (the package's objective)
        s = 1e-300
    e = lam * SQ2PI * math.exp(-0.5 * (mu / s) ** 2)
    ef = lam * math.erf(mu / (math.sqrt(2.0) * s))
    f = (ef + c_lin) * mu + c_sq * (mu * mu + s * s) - math.log(abs(s)) + s * e
    g = np.array([2 * c_sq * mu + ef + c_lin, 2 * c_sq * s + e - 1.0 / s])
    return f, g


def lap_min(mu0, s0, c_sq, c_lin, lam, sigma_free=False):
    """sigma_free (diagnostic PREDICTION_sigma-sign): the package's objective with log|sigma| and no positivity bound,
    started at the previous (mu, sigma), which may be negative."""
    if sigma_free:
        r = minimize(lap_obj, np.array([mu0, s0 if abs(s0) > 1e-12 else 1e-12]), args=(c_sq, c_lin, lam), jac=True,
                     method="L-BFGS-B")
    else:
        r = minimize(lap_obj, np.array([mu0, max(s0, 1e-8)]), args=(c_sq, c_lin, lam), jac=True, method="L-BFGS-B",
                     bounds=[(None, None), (1e-8, None)])
    return float(r.x[0]), float(r.x[1]), float(r.fun)


def lap_value(mu, s, c_sq, c_lin, lam):
    """Vectorised per-coordinate objective f (same as lap_obj's value)."""
    s = np.abs(s)
    return ((lam * erf(mu / (math.sqrt(2.0) * s)) + c_lin) * mu + c_sq * (mu ** 2 + s ** 2) - np.log(s)
            + s * lam * SQ2PI * np.exp(-0.5 * (mu / s) ** 2))


def elbo(X, Y, mu, sigma, gamma, a0, b0, lam, slab, w_mode="fixed"):
    """The surrogate ELBO of the paper's model (audit, 2026-12-08): the Jaakkola-Jordan bound at the optimal eta, minus
    KL(q || prior) with the exact Laplace KL (incl. 1/2 log(2/pi)); w fixed at a0/(a0+b0) (printed eq. 12) or, for
    w_mode='vb', the Beta-Bernoulli terms with q(w) = Beta(a0 + sum gamma, b0 + p - sum gamma). Diagnostics only."""
    s = np.abs(sigma); m = gamma * mu; Xm = X @ m; X2 = X ** 2
    eta = np.sqrt(np.maximum(X2 @ (gamma * (mu ** 2 + s ** 2)) + Xm ** 2 - X2 @ (m ** 2), 1e-300))
    lik = np.sum(-np.log1p(np.exp(-eta)) - 0.5 * eta) + (Y - 0.5) @ Xm
    if slab == "laplace":
        Eabs = s * SQ2PI * np.exp(-0.5 * (mu / s) ** 2) + mu * erf(mu / (math.sqrt(2.0) * s))
        kl_slab = lam * Eabs - np.log(lam * s) + 0.5 * math.log(2.0 / math.pi) - 0.5
    else:
        kl_slab = 0.5 * ((s ** 2 + mu ** 2) / lam ** 2 - 1.0) - np.log(s / lam)
    eps = 1e-300
    if w_mode == "vb":
        a, b = a0 + gamma.sum(), b0 + len(gamma) - gamma.sum()
        Elw, El1w = digamma(a) - digamma(a + b), digamma(b) - digamma(a + b)
        from scipy.special import betaln
        kl_w = betaln(a0, b0) - betaln(a, b) + (a - a0) * digamma(a) + (b - b0) * digamma(b) - (a + b - a0 - b0) * digamma(a + b)
    else:
        w = a0 / (a0 + b0); Elw, El1w, kl_w = math.log(w), math.log(1 - w), 0.0
    kl_bern = np.sum(gamma * (np.log(gamma + eps) - Elw) + (1 - gamma) * (np.log(1 - gamma + eps) - El1w))
    return float(lik - kl_bern - gamma @ kl_slab - kl_w)


def bound(X, Y, mu, sigma, gamma, eta, a0, b0, lam, slab):
    """The package's variational bound expression (for its stopping test only). As the audit (2026-12-08) found, it is
    not the ELBO of the model: the sign of the log1p(e^-eta) term is flipped and the erf term lacks its factor mu --
    both copied from the package's fit_logit.cpp."""
    m = gamma * mu
    yx = (Y - 0.5) @ X
    eps = np.finfo(float).eps
    b = (np.sum(np.log1p(np.exp(-eta)) - 0.5 * eta) + yx @ m
         - gamma @ (np.log(gamma + eps) - math.log(a0) + math.log(a0 + b0))
         - (1 - gamma) @ (np.log(1 - gamma + eps) - math.log(b0) + math.log(a0 + b0)))
    if slab == "laplace":
        b += gamma @ (np.log(np.abs(sigma)) + math.log(lam) - lam * SQ2PI * sigma * np.exp(-0.5 * (mu / sigma) ** 2)
                      - lam * erf(mu / (math.sqrt(2.0) * sigma)) + 0.5)
    else:
        b += np.sum(gamma * (np.log(sigma) - math.log(lam) - 0.5 * (sigma ** 2 + mu ** 2) / lam ** 2 + 0.5))
    return float(b)


def fit(X, Y, mu0, sigma0, gamma0, order, a0=1.0, b0=1.0, lam=1.0, slab="laplace", mode="jacobi", const="printed",
        skip_first=False, max_iter=1000, tol=1e-5, stop="package", sigma_free=False, eta_init="one",
        jac_gamma="old", w_mode="fixed"):
    """eta_init: 'one' (the package: eta = 1 in the first sweep) or 'start' (Algorithm 1 and the p. 6-7 text: eta from
    the initial values before the first update). jac_gamma (Jacobi only): 'old' (gamma from the iteration's objective,
    old mu_k in the cross term) or 'new' (the literal update_alpha(mu, sigma, gamma, ...) after the loop: new mu_k, old
    gamma_k). w_mode: 'fixed' (printed eq. 12: log(a0/b0)) or 'vb' (mean-field q(w) = Beta(a0 + sum gamma,
    b0 + p - sum gamma): log-odds digamma(a0 + sum gamma) - digamma(b0 + p - sum gamma), refreshed every iteration)."""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    n, p = X.shape
    mu, sigma, gamma = np.array(mu0, float), np.array(sigma0, float), np.array(gamma0, float)
    order = np.asarray(order, int)
    X2 = X ** 2
    yx = (Y - 0.5) @ X
    m = gamma * mu
    Xm = X @ m
    if eta_init == "start":
        eta = np.sqrt(np.maximum(X2 @ (gamma * (mu ** 2 + sigma ** 2)) + Xm ** 2 - X2 @ (m ** 2), 1e-300))
    else:
        eta = np.ones(n)
    h = 0.25 * np.tanh(0.5 * eta) / eta
    slab_c = (math.log(lam) + 0.5 + (LOG_SQRT_PI_2 if const == "derived" else 0.0)) if slab == "laplace" else -math.log(lam)
    prior_lo = lambda g: (digamma(a0 + g.sum()) - digamma(b0 + len(g) - g.sum())) if w_mode == "vb" \
        else (math.log(a0) - math.log(b0))
    lodds = prior_lo(gamma) + slab_c
    old_entr, old_bound, hist, it = entropy2(gamma), 0.0, [], 0
    for it in range(1, max_iter + 1):
        if w_mode == "vb":
            lodds = prior_lo(gamma) + slab_c
        c_sq = h @ X2
        if slab == "gaussian":
            sigma = 1.0 / np.sqrt(2 * c_sq + 1.0 / lam ** 2)
        if mode == "seq":
            for j in order:
                Xm -= m[j] * X[:, j]
                c_lin = 2 * (h * X[:, j]) @ Xm - yx[j]
                if slab == "laplace":
                    mu[j], sigma[j], fmin = lap_min(mu[j], sigma[j], c_sq[j], c_lin, lam, sigma_free)
                    if not (skip_first and j == 0):
                        gamma[j] = sigmoid(lodds - fmin)
                else:
                    mu[j] = -sigma[j] ** 2 * c_lin
                    if not (skip_first and j == 0):
                        gamma[j] = sigmoid(lodds + math.log(sigma[j]) + 0.5 * (mu[j] / sigma[j]) ** 2)
                m[j] = gamma[j] * mu[j]
                Xm += m[j] * X[:, j]
        else:                                               # Jacobi: one objective per iteration (Algorithm 1)
            base = Xm.copy()
            c_lin_all = 2 * ((h[:, None] * X) * (base[:, None] - X * m[None, :])).sum(0) - yx
            fmins = np.zeros(p)
            if slab == "laplace":
                new_mu, new_s = mu.copy(), sigma.copy()
                for j in range(p):
                    new_mu[j], new_s[j], fmins[j] = lap_min(mu[j], sigma[j], c_sq[j], c_lin_all[j], lam, sigma_free)
                if jac_gamma == "new":                       # literal update_alpha(mu_new, sigma_new, gamma_old)
                    Xm2 = X @ (gamma * new_mu)
                    c_lin2 = 2 * ((h[:, None] * X) * (Xm2[:, None] - X * (gamma * new_mu)[None, :])).sum(0) - yx
                    fmins = lap_value(new_mu, new_s, c_sq, c_lin2, lam)
                mu, sigma = new_mu, new_s
                gnew = sigmoid(lodds - fmins)
            else:
                mu = -sigma ** 2 * c_lin_all
                gnew = sigmoid(lodds + np.log(sigma) + 0.5 * (mu / sigma) ** 2)
            if skip_first:
                gnew[0] = gamma[0]
            gamma = gnew
            m = gamma * mu
            Xm = X @ m
        eta = np.sqrt(np.maximum(X2 @ (gamma * (mu ** 2 + sigma ** 2)) + Xm ** 2 - X2 @ (m ** 2), 1e-300))
        # (sigma enters eta, the bound and the Gaussian draws only through sigma^2 or |sigma|, as in the package)
        h = 0.25 * np.tanh(0.5 * eta) / eta
        nb = bound(X, Y, mu, sigma, gamma, eta, a0, b0, lam, slab)
        hist.append(nb)
        new_entr = entropy2(gamma)
        if np.max(np.abs(new_entr - old_entr)) <= tol:
            break
        if stop == "package" and it > 6 and nb > old_bound:   # the package's test (its i > 5 with 0-based i)
            break
        old_bound, old_entr = nb, new_entr
    converged = bool(np.max(np.abs(entropy2(gamma) - old_entr)) <= tol) if it < max_iter else False
    return dict(mu=mu, sigma=sigma, gamma=gamma, n_iter=it, bound=hist, hit_cap=(it >= max_iter),
                elbo=elbo(X, Y, mu, sigma, gamma, a0, b0, lam, slab, w_mode))
