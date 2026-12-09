"""GEMSS-pm: GEMSS's joint fit with explicit-inclusion (point-mass spike-and-slab) components; option C stage 4
(plan secs. 50.60-50.63). Named against GEMSS-sss (Gaussian components, structured prior of size D). Li et al.'s
family, not their solver.

Family   q(beta) = sum_k pi_k prod_j [alpha_kj N(mu_kj, v_kj) + (1 - alpha_kj) delta_0]   (Li et al. 2026, eq. 4)
Prior    beta_j | gamma_j ~ (1 - gamma_j) delta_0 + gamma_j N(0, tau^2),  gamma_j ~ Bernoulli(omega),
         omega fixed, or omega ~ Beta(a0, b0) with one shared mean-field q(omega) = Beta(a, b).
Lik.     Gaussian with fixed sigma: ell(beta) = ||y - X beta||^2 / (2 sigma^2) (no constant, Li et al.'s convention, so
         KL(Q || posterior) = L(Q) + log Z with their log Z).
         Logistic (y in {0, 1}, s = 2y - 1; sec. 50.64): component k uses the Jaakkola-Jordan bound with its own xi_k,
         -log sigma(s a) <= 0.5 W (t - a)^2 + c,  W = 2 lam(xi), t = s / (4 lam), c = -log sigma(xi) + xi/2 - lam xi^2
         - 1/(16 lam), lam = tanh(xi/2) / (4 xi); xi_ki^2 = E_{q_k} (x_i' beta)^2 after every sweep of component k
         (exact CAVI step), or one common xi frozen (xi_frozen; sec. 50.64 part A).
         Both are written as a per-component quadratic likelihood 0.5 sum_i W_ki (t_ki - x_i' beta)^2 + cst_k.
         Gaussian with learned noise (learn_noise=True; sec. 50.70): precision s = sigma^-2 ~ Gamma(c0, d0) with one
         shared mean-field factor q(s) = Gamma(nc, nd), outside the mixture like q(omega); the prior on beta does not
         involve sigma (tau absolute: no conjugate coupling, cf. sec. 50.27). Then W_ki = E s, cst_k = -(n/2) E log s,
         and the CAVI step is nc = c0 + n/2, nd = d0 + 0.5 sum_k pi_k E_{q_k} ||y - X beta||^2 (exact, since J does not
         involve s); the objective gains KL(q(s) || Gamma(c0, d0)).
Objective (minimised)   L(Q) = sum_k pi_k L_k - J,   J = sum_k pi_k E_{q_k} log(q_k / q)   (Li et al. Prop. 1)
         [+ KL(q(omega) || Beta(a0, b0)) when omega is learned].
Update   d(-J)/d(theta_k) = pi_k d/d(theta_k) E_{q_k}[phi_k] with phi_k = -log r_k, r_k = pi_k q_k / q held fixed
         (Li et al. App. A.3). So component k minimises L_k + E_{q_k}[phi_k]: the single-component CAVI update plus a
         penalty where it overlaps the others. Per coordinate j, with z_{-j} ~ q_k and z_j summed exactly,
           Phi0 = E[phi | z_j = 0],   Phi1(b) = E[phi | z_j = (1, b)] ~ c0 + c1 b + c2 b^2 (Bonnet-Price fit at mu, v)
         enter the CAVI update as an added precision 2 c2, a linear shift -c1 and an inclusion-logit shift -(c0 - Phi0).
         Steps are damped in the natural parameters (logit a - log(v)/2 - mu^2/(2v), mu/v, -1/(2v)).
         Weights: logit step -(L_k - D_k), D_k = KL(q_k || q) (the fixed point of the weight stationarity condition).
"""
from __future__ import annotations

import numpy as np
from scipy.special import digamma, betaln, gammaln, expit, logit as _logit

LOG2PI = np.log(2 * np.pi)
CLIP = 1e-10


def _lse(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def _softmax(a, axis):
    e = np.exp(a - np.max(a, axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# ---------------------------------------------------------------------------- compiled engine (plan sec. 50.66)
# The same arithmetic as the Python reference path (ExplicitMixture(engine="python")), compiled with numba when it is
# importable (it is in the locked environment as a transitive dependency); otherwise the Python path is used.
try:
    import numba as _nb
    HAVE_NUMBA = True
except Exception:                                            # noqa: BLE001
    HAVE_NUMBA = False

if HAVE_NUMBA:
    @_nb.njit(cache=True, parallel=True)
    def _tot_nb(g, beta, la, l1a, mu, v, logv, lw):
        """log pi_h q_h(z_s) for every draw s and component h: (S, K)."""
        S, p = beta.shape; K = la.shape[0]
        tot = np.empty((S, K))
        for s in _nb.prange(S):
            for hh in range(K):
                acc = 0.0
                for j in range(p):
                    if g[s, j]:
                        dd = beta[s, j] - mu[hh, j]
                        acc += la[hh, j] - 0.5 * (LOG2PI + logv[hh, j] + dd * dd / v[hh, j])
                    else:
                        acc += l1a[hh, j]
                tot[s, hh] = acc + lw[hh]
        return tot

    @_nb.njit(cache=True, parallel=True)
    def _overlap_nb(g, beta, la, l1a, mu, v, logv, lw, k):
        S, p = beta.shape; K = la.shape[0]
        tot = _tot_nb(g, beta, la, l1a, mu, v, logv, lw)
        lr = 0.0
        for s in range(S):
            m = tot[s, 0]
            for hh in range(1, K):
                m = max(m, tot[s, hh])
            z = 0.0
            for hh in range(K):
                z += np.exp(tot[s, hh] - m)
            lr += tot[s, k] - (m + np.log(z))
        D_k = lr / S - lw[k]
        Phi0 = np.empty(p); EP1 = np.empty(p); EP1d = np.empty(p); EP1dd = np.empty(p)
        for j in _nb.prange(p):
            L0 = np.empty(K); L1 = np.empty(K); sh = np.empty(K)
            a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0
            for s in range(S):
                b = beta[s, j]
                for hh in range(K):
                    dd = b - mu[hh, j]
                    act = la[hh, j] - 0.5 * (LOG2PI + logv[hh, j] + dd * dd / v[hh, j])
                    el = act if g[s, j] else l1a[hh, j]
                    base = tot[s, hh] - el
                    L0[hh] = base + l1a[hh, j]; L1[hh] = base + act
                    sh[hh] = -dd / v[hh, j]
                m0 = L0[0]; m1 = L1[0]
                for hh in range(1, K):
                    m0 = max(m0, L0[hh]); m1 = max(m1, L1[hh])
                z0 = 0.0; z1 = 0.0
                for hh in range(K):
                    z0 += np.exp(L0[hh] - m0); z1 += np.exp(L1[hh] - m1)
                lse0 = m0 + np.log(z0); lse1 = m1 + np.log(z1)
                a0 += lse0 - L0[k]
                a1 += lse1 - L1[k]
                gbar = 0.0; hs = 0.0
                for hh in range(K):
                    r = np.exp(L1[hh] - lse1)
                    gbar += r * sh[hh]; hs += r * (-1.0 / v[hh, j] + sh[hh] * sh[hh])
                a2 += gbar - sh[k]
                a3 += hs - gbar * gbar + 1.0 / v[k, j]
            Phi0[j] = a0 / S; EP1[j] = a1 / S; EP1d[j] = a2 / S; EP1dd[j] = a3 / S
        return Phi0, EP1, EP1d, EP1dd, D_k

    @_nb.njit(cache=True)
    def _sweep_nb(XF, W, t, h, a_k, mu_k, v_k, c1, c2, shift, lw_, tau2, rho, order, force):
        """One damped sequential CAVI sweep (in place), the Python loop of update_component compiled."""
        n, p = XF.shape
        m0 = a_k * mu_k
        Xm = np.zeros(n)
        for j in range(p):
            if m0[j] != 0.0:
                for i in range(n):
                    Xm[i] += XF[i, j] * m0[j]
        for jj in range(order.shape[0]):
            j = order[jj]
            mj = a_k[j] * mu_k[j]
            bj = 0.0
            for i in range(n):
                bj += XF[i, j] * (W[i] * (t[i] - Xm[i]))
            bj += h[j] * mj - c1[j]
            P = h[j] + 1.0 / tau2 + 2 * c2[j]
            Pm = 0.1 * (h[j] + 1.0 / tau2)
            if P < Pm:
                P = Pm
            v_new = 1.0 / P; mu_new = bj / P
            lg_new = lw_ + 0.5 * np.log(v_new / tau2) + mu_new * mu_new / (2 * v_new) - shift[j]
            if j == force:
                lg_new = 30.0
            ac = min(max(a_k[j], CLIP), 1 - CLIP)
            o0 = np.log(ac / (1 - ac)) - 0.5 * np.log(v_k[j]) - mu_k[j] ** 2 / (2 * v_k[j])
            o1 = mu_k[j] / v_k[j]; o2 = -0.5 / v_k[j]
            n0 = lg_new - 0.5 * np.log(v_new) - mu_new ** 2 / (2 * v_new)
            n1 = mu_new / v_new; n2 = -0.5 / v_new
            l0 = (1 - rho) * o0 + rho * n0; l1 = (1 - rho) * o1 + rho * n1; l2 = (1 - rho) * o2 + rho * n2
            vj = -0.5 / l2; mjn = l1 * vj
            lg = l0 + 0.5 * np.log(vj) + mjn * mjn / (2 * vj)
            lg = min(max(lg, -30.0), 30.0)
            aj = 1.0 / (1.0 + np.exp(-lg))
            d = aj * mjn - mj
            for i in range(n):
                Xm[i] += XF[i, j] * d
            a_k[j] = aj; mu_k[j] = mjn; v_k[j] = vj


class ExplicitMixture:
    """State: alpha, mu, v (K, p); log weights lw (K,); q(omega) Beta(a, b) if learned."""

    def __init__(self, X, y, K, sigma=1.0, tau=1.0, omega=None, a0=1.0, b0=1.0, seed=0, lik="gaussian",
                 xi_frozen=None, engine="auto", learn_noise=False, c0=1e-3, d0=1e-3):
        self.X = np.asarray(X, float); self.y = np.asarray(y, float)
        self.engine = ("numba" if HAVE_NUMBA else "python") if engine == "auto" else engine
        if self.engine == "numba":
            assert HAVE_NUMBA, "numba not importable"
            self.XF = np.asfortranarray(self.X)
        self.n, self.p = self.X.shape
        self.K, self.sigma, self.tau2 = K, float(sigma), float(tau) ** 2
        self.omega = omega                      # None -> learned q(omega)
        self.a0, self.b0 = a0, b0
        self.rng = np.random.default_rng(seed)
        self.lik = lik
        p, n = self.p, self.n
        self.alpha = np.full((K, p), 0.5); self.mu = np.zeros((K, p)); self.v = np.full((K, p), self.tau2)
        self.lw = np.full(K, -np.log(K))
        self.a, self.b = a0, b0
        # per-component quadratic likelihood 0.5 sum_i W_ki (t_ki - x_i' beta)^2 + cst_k; h_kj = sum_i W_ki x_ij^2
        self.W = np.full((K, n), 1.0 / self.sigma ** 2); self.t = np.tile(self.y, (K, 1)); self.cst = np.zeros(K)
        self.xi = None; self.xi_frozen = None
        if lik == "logistic":
            self.s = 2 * self.y - 1
            self.xi = np.ones((K, n))
            if xi_frozen is not None:
                self.xi_frozen = np.asarray(xi_frozen, float); self.xi[:] = self.xi_frozen[None]
            for k in range(K):
                self._set_quad(k)
        self.h = self.W @ self.X ** 2
        self.learn_noise = bool(learn_noise)
        if self.learn_noise:                         # sec. 50.70: start at E s = 1 / sigma^2 (sigma = 1: sd(y))
            assert lik == "gaussian", "learn_noise: Gaussian likelihood only"
            self.c0, self.d0 = float(c0), float(d0)
            self.x2 = (self.X ** 2).sum(0)
            nc = self.c0 + n / 2.0
            self._noise0 = (nc, nc * self.sigma ** 2)
            self._set_noise(*self._noise0)

    # ---------------------------------------------------------------- logistic bound
    @staticmethod
    def jj_lam(xi):
        xi = np.maximum(np.abs(xi), 1e-8)
        return np.tanh(xi / 2) / (4 * xi)

    def _set_quad(self, k):
        xi = np.maximum(np.abs(self.xi[k]), 1e-8)
        lam = self.jj_lam(xi)
        self.W[k] = 2 * lam
        self.t[k] = self.s / (4 * lam)
        self.cst[k] = float(np.sum(np.logaddexp(0.0, -xi) + xi / 2 - lam * xi ** 2 - 1.0 / (16 * lam)))
        if hasattr(self, "h"):
            self.h[k] = self.W[k] @ self.X ** 2

    def update_xi(self, k):
        if self.lik != "logistic" or self.xi_frozen is not None:
            return
        m = self.alpha[k] * self.mu[k]
        d = self.alpha[k] * (self.v[k] + self.mu[k] ** 2) - m ** 2
        self.xi[k] = np.sqrt((self.X @ m) ** 2 + self.X ** 2 @ d)
        self._set_quad(k)

    # ---------------------------------------------------------------- noise precision (sec. 50.70)
    def _set_noise(self, nc, nd):
        self.nc, self.nd = float(nc), float(nd)
        self.W[:] = self.nc / self.nd
        self.h = self.W @ self.X ** 2
        self.cst[:] = -0.5 * self.n * (digamma(self.nc) - np.log(self.nd))

    def sigma_hat(self):
        """1 / sqrt(E s) with learned noise, else the fixed sigma."""
        return float(np.sqrt(self.nd / self.nc)) if self.learn_noise else self.sigma

    def kl_noise(self):
        if not self.learn_noise:
            return 0.0
        a, b, a0, b0 = self.nc, self.nd, self.c0, self.d0
        return float((a - a0) * digamma(a) - gammaln(a) + gammaln(a0) + a0 * (np.log(b) - np.log(b0))
                     + a * (b0 - b) / b)

    def update_noise(self, only=None):
        """CAVI step for q(s): the mixture's expected residual sum of squares (or component `only`'s, in a single fit)."""
        if not self.learn_noise:
            return
        m = self.alpha * self.mu
        d = self.alpha * (self.v + self.mu ** 2) - m ** 2
        rss = ((self.y[None] - m @ self.X.T) ** 2).sum(1) + d @ self.x2                 # (K,)
        e = float(rss[only]) if only is not None else float(np.exp(self.lw) @ rss)
        self._set_noise(self.c0 + self.n / 2.0, self.d0 + 0.5 * e)

    # ---------------------------------------------------------------- prior terms
    def elog(self):
        if self.omega is not None:
            return np.log(self.omega), np.log1p(-self.omega)
        dab = digamma(self.a + self.b)
        return digamma(self.a) - dab, digamma(self.b) - dab

    def kl_omega(self):
        if self.omega is not None:
            return 0.0
        a, b, a0, b0 = self.a, self.b, self.a0, self.b0
        dab = digamma(a + b)
        return (betaln(a0, b0) - betaln(a, b) + (a - a0) * (digamma(a) - dab) + (b - b0) * (digamma(b) - dab))

    def update_omega(self, only=None):
        if self.omega is None:
            if only is not None:                       # a single fit of component `only` (sec. 50.70)
                s = float(self.alpha[only].sum())
            else:
                pi = np.exp(self.lw)
                s = float((pi[:, None] * self.alpha).sum())
            self.a, self.b = self.a0 + s, self.b0 + self.p - s

    # ---------------------------------------------------------------- component objectives
    def comp_KL(self, alpha=None, mu=None, v=None):
        """KL(q_k || prior | q(omega)) per component, (K,)."""
        alpha = self.alpha if alpha is None else alpha
        mu = self.mu if mu is None else mu
        v = self.v if v is None else v
        a = np.clip(alpha, CLIP, 1 - CLIP)
        el, el1 = self.elog()
        klg = a * (np.log(a) - el) + (1 - a) * (np.log1p(-a) - el1)
        kls = alpha * 0.5 * ((v + mu ** 2) / self.tau2 - 1.0 + np.log(self.tau2 / v))
        return (klg + kls).sum(1)

    def comp_L(self, alpha=None, mu=None, v=None):
        """L_k = E_{q_k} ell + KL(q_k || prior | q(omega)), (K,). ell: the Gaussian loss without constant, or the
        component's logistic bound (with its constant)."""
        alpha = self.alpha if alpha is None else alpha
        mu = self.mu if mu is None else mu
        v = self.v if v is None else v
        m = alpha * mu
        d = alpha * (v + mu ** 2) - m ** 2
        R = self.t - m @ self.X.T                                             # (K, n)
        Eell = 0.5 * ((self.W * R ** 2).sum(1) + (self.h * d).sum(1)) + self.cst
        return Eell + self.comp_KL(alpha, mu, v)

    def nll_true_mc(self, k, N=4096):
        """E_{q_k} [-log p(y | beta)] for the logistic likelihood by Monte Carlo: (mean, s.e.)."""
        g, beta = self.sample(k, N)
        a = (g * beta) @ self.X.T                                             # (N, n)
        val = np.logaddexp(0.0, -self.s[None] * a).sum(1)
        return float(val.mean()), float(val.std() / np.sqrt(N))

    def objective_true(self, S=16384, N=4096):
        """L_true(Q) with the exact logistic likelihood (E_q log-lik by Monte Carlo) and its s.e."""
        pi = np.exp(self.lw)
        nll = np.array([self.nll_true_mc(k, N) for k in range(self.K)])
        J, seJ = self.J_estimate(S) if self.K > 1 else (0.0, 0.0)
        L = float(pi @ (nll[:, 0] + self.comp_KL()) - J + self.kl_omega())
        return L, float(np.sqrt((pi ** 2 * nll[:, 1] ** 2).sum() + seJ ** 2))

    # ---------------------------------------------------------------- sampling and overlap terms
    def _coord_logdens(self, beta):
        """Per-coordinate log densities of every component at the active values beta (S, p): (S, K, p) active,
        (K, p) inactive."""
        a = np.clip(self.alpha, CLIP, 1 - CLIP)
        act = (np.log(a)[None] - 0.5 * (LOG2PI + np.log(self.v)[None] + (beta[:, None, :] - self.mu[None]) ** 2
                                        / self.v[None]))
        return act, np.log1p(-a)

    def sample(self, k, S):
        g = self.rng.random((S, self.p)) < self.alpha[k]
        beta = self.mu[k] + np.sqrt(self.v[k]) * self.rng.standard_normal((S, self.p))
        return g, beta

    def _nb_args(self):
        a = np.clip(self.alpha, CLIP, 1 - CLIP)
        return np.log(a), np.log1p(-a), self.mu, self.v, np.log(self.v), self.lw

    def overlap_terms(self, k, S):
        """Phi0 (p,), E Phi1, E Phi1', E Phi1'' (p,) for component k, and D_k = KL(q_k || q) at the full draws."""
        g, beta = self.sample(k, S)
        if self.engine == "numba":
            return _overlap_nb(g, beta, *self._nb_args(), k)
        act, ina = self._coord_logdens(beta)
        elem = np.where(g[:, None, :], act, ina[None])                       # (S, K, p)
        tot = elem.sum(2) + self.lw[None]                                      # log pi_h q_h(z), (S, K)
        lr_full = tot[:, k] - _lse(tot, 1)                                     # log r_k(z)
        D_k = float(np.mean(lr_full) - self.lw[k])
        base = tot[:, :, None] - elem                                          # (S, K, p)
        L0 = base + ina[None]
        L1 = base + act
        phi0 = -(L0[:, k] - _lse(L0, 1))                                       # (S, p)
        phi1 = -(L1[:, k] - _lse(L1, 1))
        rho = _softmax(L1, 1)                                                  # (S, K, p)
        s = -(beta[:, None, :] - self.mu[None]) / self.v[None]                 # d log q_h / d beta_j
        gbar = (rho * s).sum(1)
        d1 = gbar - s[:, k]                                                    # phi'
        d2 = (rho * (-1.0 / self.v[None] + s ** 2)).sum(1) - gbar ** 2 + 1.0 / self.v[k][None]   # phi''
        return phi0.mean(0), phi1.mean(0), d1.mean(0), d2.mean(0), D_k

    # ---------------------------------------------------------------- component update
    def update_component(self, k, S, rho, order=None, force=None, coupled=True):
        """One damped sequential CAVI sweep of component k with the overlap penalty (held fixed during the sweep)."""
        p = self.p
        mu_k, v_k, a_k = self.mu[k].copy(), self.v[k].copy(), self.alpha[k].copy()
        if coupled and self.K > 1:
            Phi0, EP1, EP1d, EP1dd, D_k = self.overlap_terms(k, S)
            c2 = 0.5 * EP1dd
            c1 = EP1d - 2 * c2 * mu_k
            c0 = EP1 - c1 * mu_k - c2 * (mu_k ** 2 + v_k)
            shift = c0 - Phi0
        else:
            c1 = c2 = shift = np.zeros(p); D_k = 0.0
        el, el1 = self.elog()
        lw_ = el - el1
        if self.engine == "numba":
            od = np.arange(p) if order is None else np.asarray(order, np.int64)
            _sweep_nb(self.XF, self.W[k], self.t[k], self.h[k], a_k, mu_k, v_k, np.asarray(c1, float),
                      np.asarray(c2, float), np.asarray(shift, float), float(lw_), self.tau2, float(rho), od,
                      -1 if force is None else int(force))
            self.alpha[k], self.mu[k], self.v[k] = a_k, mu_k, v_k
            self.update_xi(k)
            return D_k
        Xm = self.X @ (a_k * mu_k)
        Wk, tk, hk = self.W[k], self.t[k], self.h[k]
        order = range(p) if order is None else order
        for j in order:
            xj = self.X[:, j]
            mj = a_k[j] * mu_k[j]
            bj = xj @ (Wk * (tk - Xm)) + hk[j] * mj - c1[j]
            P = hk[j] + 1.0 / self.tau2 + 2 * c2[j]
            P = max(P, 0.1 * (hk[j] + 1.0 / self.tau2))
            v_new, mu_new = 1.0 / P, bj / P
            lg_new = lw_ + 0.5 * np.log(v_new / self.tau2) + mu_new ** 2 / (2 * v_new) - shift[j]
            if force is not None and j == force:
                lg_new = 30.0
            # damped step in natural parameters
            ac = np.clip(a_k[j], CLIP, 1 - CLIP)
            lam_o = np.array([_logit(ac) - 0.5 * np.log(v_k[j]) - mu_k[j] ** 2 / (2 * v_k[j]), mu_k[j] / v_k[j],
                              -0.5 / v_k[j]])
            lam_n = np.array([lg_new - 0.5 * np.log(v_new) - mu_new ** 2 / (2 * v_new), mu_new / v_new, -0.5 / v_new])
            lam = (1 - rho) * lam_o + rho * lam_n
            v_j = -0.5 / lam[2]; m_j = lam[1] * v_j
            lg = lam[0] + 0.5 * np.log(v_j) + m_j ** 2 / (2 * v_j)
            a_j = expit(np.clip(lg, -30, 30))
            Xm += xj * (a_j * m_j - mj)
            a_k[j], mu_k[j], v_k[j] = a_j, m_j, v_j
        self.alpha[k], self.mu[k], self.v[k] = a_k, mu_k, v_k
        self.update_xi(k)
        return D_k

    def update_weights(self, D, rho_w, floor=np.log(1e-8)):
        L = self.comp_L()
        h = L - np.asarray(D)
        lw = self.lw - rho_w * (h - np.sum(np.exp(self.lw) * h))
        lw = np.maximum(lw - _lse(lw, 0), floor)
        self.lw = lw - _lse(lw, 0)

    # ---------------------------------------------------------------- fitting
    def init_screened(self, sweeps=30, seeds=None):
        """Component k starts on the k-th feature by |X'y| (forced in for `sweeps` uncoupled CAVI sweeps)."""
        if seeds is None:
            seeds = np.argsort(-np.abs(self.X.T @ self.y), kind="stable")
        for k in range(self.K):
            f = int(seeds[k % len(seeds)])
            self.alpha[k] = 0.5 * np.ones(self.p) if self.omega is None else np.full(self.p, self.omega)
            self.mu[k] = 0.0; self.v[k] = self.tau2
            for _ in range(sweeps):
                self.update_component(k, 0, 1.0, force=f, coupled=False)
        self.update_omega()

    def meanfield_multistart(self, k, n_starts=10, max_sweeps=1500, tol=1e-8):
        """Component k <- the lowest-objective uncoupled single fit over n_starts CAVI runs (plan sec. 50.62; Li et
        al. App. D): initial inclusion omega (1/2 if learned), initial means alternating 0 and v_j X_j'W t, coordinate
        order natural for the first two starts, random permutations after. Returns the chosen objective."""
        a0 = 0.5 if self.omega is None else self.omega
        best = None
        for s in range(n_starts):
            order = np.arange(self.p) if s < 2 else self.rng.permutation(self.p)
            if self.lik == "logistic" and self.xi_frozen is None:
                self.xi[k] = 1.0; self._set_quad(k)
            if self.learn_noise:
                # sec. 50.70: with learned noise the single fit is the full single-component CAVI (beta, q(omega),
                # q(s)). With q(omega) frozen at its prior mean 1/2, as in the fixed-noise starts, a large sigma sends
                # thousands of coordinates back to half-included at prior variance, whose variance inflates sigma
                # further (check N4, first run: sigma_hat 38 at p 5000).
                self._set_noise(*self._noise0)
                self.a, self.b = self.a0, self.b0
            vj = 1.0 / (self.h[k] + 1.0 / self.tau2)
            self.alpha[k] = a0; self.v[k] = vj
            self.mu[k] = 0.0 if s % 2 == 0 else vj * (self.X.T @ (self.W[k] * self.t[k]))
            for _ in range(max_sweeps):
                A0, M0 = self.alpha[k].copy(), self.alpha[k] * self.mu[k]
                N0 = (self.nd / self.nc, self.a / (self.a + self.b)) if self.learn_noise else (0.0, 0.0)
                self.update_component(k, 0, 1.0, order=order, coupled=False)
                if self.learn_noise:
                    self.update_omega(only=k)
                    self.update_noise(only=k)
                dn = (max(abs(self.nd / self.nc - N0[0]), abs(self.a / (self.a + self.b) - N0[1]))
                      if self.learn_noise else 0.0)
                if max(np.max(np.abs(self.alpha[k] - A0)), np.max(np.abs(self.alpha[k] * self.mu[k] - M0)), dn) < tol:
                    break
            L = float(self.comp_L()[k]) + self.kl_noise()
            if self.learn_noise:
                L += self.kl_omega()
            if best is None or L < best[0]:
                best = (L, self.alpha[k].copy(), self.mu[k].copy(), self.v[k].copy(),
                        (self.nc, self.nd, self.a, self.b) if self.learn_noise else None)
        self.alpha[k], self.mu[k], self.v[k] = best[1], best[2], best[3]
        if self.learn_noise:
            self._set_noise(*best[4][:2]); self.a, self.b = best[4][2], best[4][3]
        self.update_xi(k)
        return best[0]

    def fit(self, n_iter=300, S=256, rho0=0.5, decay=30.0, rho_w0=0.5, coupled=True):
        trace = []
        for t in range(n_iter):
            rho = rho0 / (1 + t / decay)
            D = np.zeros(self.K)
            for k in self.rng.permutation(self.K):
                D[k] = self.update_component(k, S, rho, coupled=coupled)
            if self.K > 1 and coupled:
                self.update_weights(D, rho_w0 / (1 + t / decay))
            self.update_omega()
            self.update_noise()
            if t % 25 == 0 or t == n_iter - 1:
                trace.append((t, self.objective(S=1024)[0]))
        return trace

    # ---------------------------------------------------------------- evaluation
    def J_estimate(self, N=16384):
        """J = sum_k pi_k E_{q_k} log(q_k / q) on fresh draws; returns (J, Monte Carlo s.e.)."""
        pi = np.exp(self.lw); J = 0.0; var = 0.0
        for k in range(self.K):
            if pi[k] < 1e-12:
                continue
            if self.engine == "numba":
                # batches bound the memory at large p; one batch (the Python path's draws) when N p is small
                B = N if N * self.p <= 2e7 else max(1, int(2e7 // self.p))
                vals = []
                for b0 in range(0, N, B):
                    g, beta = self.sample(k, min(B, N - b0))
                    tot = _tot_nb(g, beta, *self._nb_args())
                    vals.append(tot[:, k] - self.lw[k] - _lse(tot, 1))
                val = np.concatenate(vals)
            else:
                g, beta = self.sample(k, N)
                act, ina = self._coord_logdens(beta)
                tot = np.where(g[:, None, :], act, ina[None]).sum(2) + self.lw[None]
                val = tot[:, k] - self.lw[k] - _lse(tot, 1)
            J += pi[k] * val.mean(); var += pi[k] ** 2 * val.var() / N
        return J, np.sqrt(var)

    def objective(self, S=16384):
        """L(Q) (minimised) and its Monte Carlo s.e."""
        pi = np.exp(self.lw)
        J, se = self.J_estimate(S) if self.K > 1 else (0.0, 0.0)
        return float(pi @ self.comp_L() - J + self.kl_omega() + self.kl_noise()), se

    def pip(self):
        return np.exp(self.lw) @ self.alpha

    def block_probs(self, B):
        """Q(gamma_B = b) for all 2^|B| patterns b (rows of itertools.product order)."""
        from itertools import product
        pats = np.array(list(product([0, 1], repeat=len(B))))
        a = np.clip(self.alpha[:, B], 0, 1)                                    # (K, |B|)
        pr = np.prod(np.where(pats[None] == 1, a[:, None, :], 1 - a[:, None, :]), axis=2)   # (K, 2^|B|)
        return np.exp(self.lw) @ pr, pats

    def solutions(self, thr=0.5):
        """Distinct component supports {j : alpha_kj > thr} with summed weights, largest first."""
        out = {}
        for k in range(self.K):
            s = tuple(np.flatnonzero(self.alpha[k] > thr))
            out[s] = out.get(s, 0.0) + float(np.exp(self.lw[k]))
        return sorted(out.items(), key=lambda x: -x[1])


def exact_posterior(X, y, sigma=1.0, tau=1.0, omega=0.5):
    """Enumerate all 2^p supports (Gaussian slab, fixed omega). log Z in Li et al.'s convention (no 2 pi sigma^2
    constant). Returns logZ, support log-probabilities, masks, PIPs."""
    from itertools import product
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, p = X.shape
    G = X.T @ X / sigma ** 2; hh = X.T @ y / sigma ** 2; yy = y @ y / sigma ** 2
    masks = np.array(list(product([0, 1], repeat=p)), int)
    lm = np.empty(len(masks))
    for i, mk in enumerate(masks):
        idx = np.flatnonzero(mk); s = len(idx)
        lz = -0.5 * yy
        if s:
            A = G[np.ix_(idx, idx)] + np.eye(s) / tau ** 2
            Lc = np.linalg.cholesky(A)
            u = np.linalg.solve(Lc, hh[idx])
            lz += -np.log(np.diag(Lc)).sum() - s * np.log(tau) + 0.5 * u @ u
        lm[i] = lz + s * np.log(omega) + (p - s) * np.log1p(-omega)
    logZ = float(_lse(lm, 0))
    lp = lm - logZ
    return dict(logZ=logZ, logprob=lp, masks=masks, pip=np.exp(lp) @ masks)
