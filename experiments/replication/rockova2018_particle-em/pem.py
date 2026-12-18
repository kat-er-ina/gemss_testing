"""Particle EM (Rockova 2018, JASA 113:1684-1697), written from the paper (secs. 2-3, Table 1, eqs. 6-27). No public code exists.
Sets are stored as integers; bit j = feature j. Noise variance known (sec. 6).
"""
import numpy as np
from math import log, log1p
from scipy.special import digamma, betaln


class Model:
    """Continuous spike and slab: beta_i ~ N(0, v1) or N(0, v0); inclusion theta ~ Beta(a, b), or fixed odds."""
    def __init__(s, X, y, v0, v1, sigma2=1.0, a=1.0, b=None, omega=None):
        s.p = X.shape[1]; s.XX = X.T @ X; s.Xy = X.T @ y; s.yy = float(y @ y)
        s.v0, s.v1, s.s2, s.a, s.b, s.om = v0, v1, sigma2, a, (s.p if b is None else b), omega
        s.cache = {}

    def bits(s, g):
        return np.array([(g >> j) & 1 for j in range(s.p)])

    def stats(s, g):
        """log pi(gamma | Y) + const (eq. 26), E beta_i^2 (eq. 13), E logit theta (eq. 14) of set g"""
        if g not in s.cache:
            z = s.bits(g); m = int(z.sum()); d = np.where(z == 1, 1 / s.v1, 1 / s.v0)
            L = np.linalg.cholesky(s.XX + s.s2 * np.diag(d))
            Li = np.linalg.solve(L, np.eye(s.p)); C = Li.T @ Li
            mu = C @ s.Xy
            lm = 0.5 * np.log(d).sum() - np.log(np.diag(L)).sum() + 0.5 * s.p * log(s.s2) - 0.5 / s.s2 * (s.yy - s.Xy @ mu)
            if s.om is None:
                lm += betaln(s.a + m, s.b + s.p - m) - betaln(s.a, s.b)
                odds = float(digamma(s.a + m) - digamma(s.b + s.p - m))
            else:
                odds = log(s.om / (1 - s.om)); lm += m * log(s.om) + (s.p - m) * log1p(-s.om)
            s.cache[g] = (float(lm), mu ** 2 + s.s2 * np.diag(C), odds)
        return s.cache[g]

    def log_post_all(s):
        """normalised log pi(gamma | Y) over all 2^p sets (index = integer code), vectorised by set size blocks"""
        out = np.empty(2 ** s.p)
        for lo in range(0, 2 ** s.p, 4096):
            g = np.arange(lo, min(lo + 4096, 2 ** s.p)); Z = (g[:, None] >> np.arange(s.p)) & 1
            D = np.where(Z == 1, 1 / s.v1, 1 / s.v0); m = Z.sum(1)
            A = s.XX[None] + s.s2 * D[:, :, None] * np.eye(s.p)[None]
            L = np.linalg.cholesky(A); u = np.linalg.solve(L, np.broadcast_to(s.Xy[:, None], (len(g), s.p, 1)))[..., 0]
            lm = (0.5 * np.log(D).sum(1) - np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1) + 0.5 / s.s2 * (u ** 2).sum(1))
            lm += (betaln(s.a + m, s.b + s.p - m) if s.om is None else m * log(s.om) + (s.p - m) * log1p(-s.om))
            out[lo:lo + len(g)] = lm
        c = out.max(); return out - c - log(np.exp(out - c).sum())


def rise(a, w):
    """[h(a + w) - h(a)] / w for h(x) = -x log x: the entropy gained per unit weight by adding w to a set of weight a"""
    return -log(w) if a <= 0 else -(log(a + w) + (a / w * log1p(w / a) if w / a > 1e-12 else 1.0))


def particle_em(mod, G, lam=1.0, max_iter=200, max_sweep=100, order="feature", split=True):
    """G: list of K starting sets (integers). Returns (sets, weights, iterations). Table 1 of the paper.
    Diagnostic readings only: order "particle"; max_sweep 1; split False (weights not divided among copies)."""
    K, p = len(G), mod.p; G = list(G); w = np.full(K, 1.0 / K); quiet = 0
    for it in range(1, max_iter + 1):
        old = list(G)
        E = {g: mod.stats(g) for g in set(G)}                                                    # E-step, unique sets
        base = {g: 0.5 * (log(mod.v0 / mod.v1) - (1 / mod.v1 - 1 / mod.v0) * e[1]) + e[2] for g, e in E.items()}
        ev = [base[g] for g in G]                                                                # eq. 20 without entropy
        W = {}
        for g, x in zip(G, w):
            W[g] = W.get(g, 0.0) + x
        n = {}
        for g in G:
            n[g] = n.get(g, 0) + 1
        sites = [(j, k) for j in range(p) for k in range(K)] if order == "feature" else [(j, k) for k in range(K) for j in range(p)]
        for _ in range(max_sweep):
            flips = 0
            for j, k in sites:
                g = G[k]; g0, g1 = g & ~(1 << j), g | (1 << j); x = w[k]; q = ev[k][j]
                if lam:
                    W[g] -= x; n[g] -= 1
                    if n[g] == 0:
                        del W[g], n[g]
                    q += lam * (rise(W.get(g1, 0.0), x) - rise(W.get(g0, 0.0), x))
                new = g1 if q > 0 else g0
                if lam:
                    W[new] = W.get(new, 0.0) + x; n[new] = n.get(new, 0) + 1
                if new != g:
                    G[k] = new; flips += 1
            if flips == 0 or lam == 0:
                break
        u = list(dict.fromkeys(G)); lp = np.array([mod.stats(g)[0] for g in u])                  # weights, eqs. 25-27
        lw = lp / lam if lam else lp
        pw = np.exp(lw - lw.max()); pw /= pw.sum(); cnt = {g: G.count(g) for g in u} if K <= 200 else None
        if cnt is None:
            cnt = {}
            for g in G:
                cnt[g] = cnt.get(g, 0) + 1
        share = {g: max(float(x) / (cnt[g] if split else 1), 1e-300) for g, x in zip(u, pw)}
        w = np.array([share[g] for g in G])
        quiet = quiet + 1 if G == old else 0
        if quiet >= 2:
            break
    return G, w, it
