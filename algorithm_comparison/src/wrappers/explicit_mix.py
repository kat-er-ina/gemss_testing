"""GEMSS-pm: GEMSS's joint fit with explicit-inclusion (point-mass spike-and-slab) components; option C stage 4
(plan secs. 50.60-50.63). Named against GEMSS-sss (Gaussian components, structured prior of size D). Li et al.'s
family, not their solver.

Family   q(beta) = sum_k pi_k prod_j [alpha_kj N(mu_kj, v_kj) + (1 - alpha_kj) delta_0]   (Li et al. 2026, eq. 4)
Prior    beta_j | gamma_j ~ (1 - gamma_j) delta_0 + gamma_j N(0, tau^2),  gamma_j ~ Bernoulli(omega),
         omega fixed, or omega ~ Beta(a0, b0) with one shared mean-field q(omega) = Beta(a, b).
Lik.     Gaussian with fixed sigma: ell(beta) = ||y - X beta||^2 / (2 sigma^2) (no constant, Li et al.'s convention, so
         KL(Q || posterior) = L(Q) + log Z with their log Z). The coordinate update is written for any quadratic
         likelihood 0.5 sum_i W_i (t_i - x_i' beta)^2 so the Jaakkola-Jordan bound can be added later (stage 4, step 2).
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
from scipy.special import digamma, betaln, expit, logit as _logit

LOG2PI = np.log(2 * np.pi)
CLIP = 1e-10


def _lse(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def _softmax(a, axis):
    e = np.exp(a - np.max(a, axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


class ExplicitMixture:
    """State: alpha, mu, v (K, p); log weights lw (K,); q(omega) Beta(a, b) if learned."""

    def __init__(self, X, y, K, sigma=1.0, tau=1.0, omega=None, a0=1.0, b0=1.0, seed=0):
        self.X = np.asarray(X, float); self.y = np.asarray(y, float)
        self.n, self.p = self.X.shape
        self.K, self.sigma, self.tau2 = K, float(sigma), float(tau) ** 2
        self.omega = omega                      # None -> learned q(omega)
        self.a0, self.b0 = a0, b0
        self.rng = np.random.default_rng(seed)
        self.W = np.full(self.n, 1.0 / self.sigma ** 2)   # quadratic-likelihood weights and targets (Gaussian)
        self.t = self.y.copy()
        self.h = (self.X ** 2 * self.W[:, None]).sum(0)    # sum_i W_i x_ij^2
        p = self.p
        self.alpha = np.full((K, p), 0.5); self.mu = np.zeros((K, p)); self.v = np.full((K, p), self.tau2)
        self.lw = np.full(K, -np.log(K))
        self.a, self.b = a0, b0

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

    def update_omega(self):
        if self.omega is None:
            pi = np.exp(self.lw)
            s = float((pi[:, None] * self.alpha).sum())
            self.a, self.b = self.a0 + s, self.b0 + self.p - s

    # ---------------------------------------------------------------- component objectives
    def comp_L(self, alpha=None, mu=None, v=None):
        """L_k = E_{q_k} ell + KL(q_k || prior | q(omega)), (K,). Gaussian likelihood, ell without constant."""
        alpha = self.alpha if alpha is None else alpha
        mu = self.mu if mu is None else mu
        v = self.v if v is None else v
        a = np.clip(alpha, CLIP, 1 - CLIP)
        m = alpha * mu
        d = alpha * (v + mu ** 2) - m ** 2
        R = self.t[:, None] - self.X @ m.T                                   # (n, K)
        Eell = 0.5 * ((self.W[:, None] * R ** 2).sum(0) + (self.h[None] * d).sum(1))
        el, el1 = self.elog()
        klg = a * (np.log(a) - el) + (1 - a) * (np.log1p(-a) - el1)
        kls = alpha * 0.5 * ((v + mu ** 2) / self.tau2 - 1.0 + np.log(self.tau2 / v))
        return Eell + (klg + kls).sum(1)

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

    def overlap_terms(self, k, S):
        """Phi0 (p,), E Phi1, E Phi1', E Phi1'' (p,) for component k, and D_k = KL(q_k || q) at the full draws."""
        g, beta = self.sample(k, S)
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
        Xm = self.X @ (a_k * mu_k)
        order = range(p) if order is None else order
        for j in order:
            xj = self.X[:, j]
            mj = a_k[j] * mu_k[j]
            bj = xj @ (self.W * (self.t - Xm)) + self.h[j] * mj - c1[j]
            P = self.h[j] + 1.0 / self.tau2 + 2 * c2[j]
            P = max(P, 0.1 * (self.h[j] + 1.0 / self.tau2))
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
        vj = 1.0 / (self.h + 1.0 / self.tau2)
        best = None
        for s in range(n_starts):
            order = np.arange(self.p) if s < 2 else self.rng.permutation(self.p)
            self.alpha[k] = a0; self.v[k] = vj
            self.mu[k] = 0.0 if s % 2 == 0 else vj * (self.X.T @ (self.W * self.t))
            for _ in range(max_sweeps):
                A0, M0 = self.alpha[k].copy(), self.alpha[k] * self.mu[k]
                self.update_component(k, 0, 1.0, order=order, coupled=False)
                if max(np.max(np.abs(self.alpha[k] - A0)), np.max(np.abs(self.alpha[k] * self.mu[k] - M0))) < tol:
                    break
            L = float(self.comp_L()[k])
            if best is None or L < best[0]:
                best = (L, self.alpha[k].copy(), self.mu[k].copy(), self.v[k].copy())
        self.alpha[k], self.mu[k], self.v[k] = best[1], best[2], best[3]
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
        return float(pi @ self.comp_L() - J + self.kl_omega()), se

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
