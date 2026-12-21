"""Plan sec. 50.101 (scale step, part 1): the build-up alone when it may only score the feature sets it lists, as it
must once p is in the hundreds. Same problems and A2 objective as a2_exact.py (sec. 50.98); the exact answer is used
only afterwards, to score the result.

What changes against the build-up of a2_exact.py (a2_build, best_w=True; the 'buildw' arm):
  Listed objective  the KL and its gradient are sums over a list of sets: for each component its sets in decreasing
                    probability (flip cost |logit|) until they hold >= 1 - 1e-3 of its mass (at most CAP sets; all
                    single flips always), union over components. A fit relists after each L-BFGS run and refits until
                    the list stops growing (at most MAX_ROUNDS). The objective is the truncated sum
                    F_L = sum_L q (log q - log p^), with its exact gradient; on the full list it equals a2_obj.
  Target            log p^(set) = score(set) - log Z^, score = log marginal likelihood + prior (as em.exact_posterior),
                    computed when a set is first needed; log Z^ = log-sum over the sets scored so far (<= log Z, so
                    the listed objective slightly favours keeping mass on listed sets). Shared by the starts of a fit.
  Search            under_covered: the same Metropolis-Hastings over sets on log gain, the gain of each visited set
                    computed from the component parameters, its score and the listed KL.
  Placement         place(): rest KL and start KL on the listed sets; only sharpness values whose component can be
                    listed to 1 - 1e-3 within CAP sets are candidates (0.9 is not at 15 or 20 features).
  First component   cannot be fitted from random logits without every set: it starts on the best set found by a search
                    over the score (from the set {theta > 0} of the first block of the random vector, as before), at
                    the listable sharpness with the lowest start KL, and is then fitted.
  Choice of start   the best of 5 starts is chosen by the listed KL (recomputed with the final log Z^), not the exact one.
Control arm xbuild0: a2_build(best_w=True) on the full enumeration with only the first component started as above (all
  of SHARP allowed). lbuild against xbuild0: the list; xbuild0 against buildw (sec. 50.99): the first-component start.
Usage   a2_listed.py --check
        a2_listed.py --dataset diabetes --seeds 11 ... 20 --K 3 --group-size 4 [--arms lbuild xbuild0] --out x.csv
"""
import argparse, csv, heapq, json, os, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2_exact as ax                                       # noqa: E402

em, TAU, SHARP, LOG9 = ax.em, ax.TAU, ax.SHARP, ax.LOG9
TARGET, CAP, MAX_ROUNDS = 1 - 1e-3, 5000, 10


# ------------------------------------------------------------------------------------------------ target and lists
def key(g):
    return np.asarray(g, np.uint8).tobytes()


class Target:
    """p(gamma | y) as the listed build-up sees it: the unnormalised log-probability of a set, computed when first
    needed and cached (n_scored = how many sets were ever scored)."""
    def __init__(self, Xs, y, sigma, tau, om):
        X = np.asarray(Xs, float); y = np.asarray(y, float); self.p = X.shape[1]
        self.G = X.T @ X / sigma ** 2; self.hh = X.T @ y / sigma ** 2; self.yy = float(y @ y / sigma ** 2)
        self.tau, self.lo, self.l1o = tau, float(np.log(om)), float(np.log1p(-om))
        self.cache = {}

    def score(self, g):
        k = key(g); v = self.cache.get(k)
        if v is None:
            idx = np.flatnonzero(g); s = len(idx); lz = -0.5 * self.yy
            if s:
                Lc = np.linalg.cholesky(self.G[np.ix_(idx, idx)] + np.eye(s) / self.tau ** 2)
                u = np.linalg.solve(Lc, self.hh[idx])
                lz += -np.log(np.diag(Lc)).sum() - s * np.log(self.tau) + 0.5 * u @ u
            v = float(lz + s * self.lo + (self.p - s) * self.l1o)
            self.cache[k] = v
        return v

    def logZ(self):
        return float(logsumexp(np.fromiter(self.cache.values(), float)))


def list_component(th, target=TARGET, cap=CAP):
    """One component's sets in decreasing probability: flips of its most probable set {theta > 0} ordered by total flip
    cost |theta| (a heap over subsets of flips, each subset generated once), until they hold >= target of its mass or
    cap sets; then every single flip added. Returns masks (n, p) uint8, mass held, complete (target reached or every set
    listed, i.e. not stopped by the cap)."""
    p = len(th); mode = (th > 0).astype(np.uint8); c = np.abs(np.asarray(th, float))
    l0 = -float(np.logaddexp(0.0, -c).sum())                               # log q(most probable set)
    order = np.argsort(c, kind="stable"); cs = c[order]
    subs = [()]; mass = float(np.exp(l0)); heap = [(float(cs[0]), (0,))] if p else []
    while heap and mass < target and len(subs) < cap:
        cost, sub = heapq.heappop(heap)
        subs.append(sub); mass += float(np.exp(l0 - cost))
        i = sub[-1]
        if i + 1 < p:
            heapq.heappush(heap, (cost + float(cs[i + 1]), sub + (i + 1,)))
            heapq.heappush(heap, (cost - float(cs[i]) + float(cs[i + 1]), sub[:-1] + (i + 1,)))
    complete = mass >= target or not heap
    list_component.n_heap = len(subs)                                      # check L3
    have = {s[0] for s in subs if len(s) == 1}
    for j in range(p):
        if j not in have:
            subs.append((j,)); mass += float(np.exp(l0 - cs[j]))
    out = np.repeat(mode[None], len(subs), 0)
    for r, sub in enumerate(subs):
        if sub:
            out[r, order[list(sub)]] ^= 1
    return out, mass, complete


def list_mixture(z, K, p, target=TARGET, cap=CAP):
    """Union of the components' lists (dict key -> mask) and the smallest mass held by a component's list."""
    th = z[:K * p].reshape(K, p); keys, cov = {}, []
    for k in range(K):
        m, c, _ = list_component(th[k], target, cap); cov.append(c)
        for row in m:
            keys.setdefault(row.tobytes(), row)
    return keys, min(cov)


def rows(keys, T, lz):
    M = np.array(list(keys.values()), float)
    return M, np.array([T.score(g) for g in keys.values()]) - lz


# ------------------------------------------------------------------------------------------------ listed objective
def lq_trunc(z, M, K):
    """log q~ on the listed rows M: the mixture with each component restricted to the list and renormalised there."""
    p = M.shape[1]
    th = z[:K * p].reshape(K, p); ph = z[K * p:]
    lqk = M @ (-np.logaddexp(0, -th)).T + (1 - M) @ (-np.logaddexp(0, th)).T
    return logsumexp(lqk - logsumexp(lqk, axis=0) + (ph - logsumexp(ph)), axis=1)


def a2_obj_L(z, M, lp, K):
    """KL(q~ || p) on the listed sets and its exact gradient, q~ = the mixture with each component restricted to the list
    and renormalised there (a proper distribution on the list, so the KL is >= 0 and moving mass off the list gains
    nothing). Gradient as ax.a2_obj with each component's inclusion probabilities replaced by their means on the list.
    On the full enumeration it equals ax.a2_obj (check L1)."""
    p = M.shape[1]
    th = z[:K * p].reshape(K, p); ph = z[K * p:]
    la, l1a = -np.logaddexp(0, -th), -np.logaddexp(0, th)
    lqk = M @ la.T + (1 - M) @ l1a.T
    lqk = lqk - logsumexp(lqk, axis=0)
    lpi = ph - logsumexp(ph)
    A = lqk + lpi
    lq = logsumexp(A, axis=1); q = np.exp(lq)
    D = lq - lp; F = float(q @ D)
    Rk = np.exp(A); RD = Rk.T @ D
    abar = np.exp(lqk).T @ M                                               # (K, p) inclusion means on the list
    gth = (Rk * D[:, None]).T @ M - abar * RD[:, None]
    gph = RD - np.exp(lpi) * F
    return F, np.concatenate([gth.ravel(), gph])


def a2_run_L(z0, M, lp, K, maxiter=3000):
    """ax.a2_run on the listed sets (same bounds and tolerances)."""
    p = M.shape[1]
    r = minimize(a2_obj_L, z0, args=(M, lp, K), jac=True, method="L-BFGS-B",
                 bounds=[(-25, 25)] * (K * p) + [(-40, 40)] * K,
                 options=dict(maxiter=maxiter, maxfun=4 * maxiter, ftol=1e-13, gtol=1e-9))
    return float(r.fun), r.x


def fit_L(z, K, T, target=TARGET, cap=CAP):
    """Fit on the list of z's components; relist after each run, refit until the list stops growing. Returns the listed
    KL, parameters and a record (rounds, list size, smallest component coverage, mass of q left off the list, log Z^)."""
    p = T.p
    keys, cov = list_mixture(z, K, p, target, cap)
    for rnd in range(1, MAX_ROUNDS + 1):
        for g in keys.values():
            T.score(g)
        lz = T.logZ(); M, lp = rows(keys, T, lz)
        F, z = a2_run_L(z, M, lp, K)
        new, cov = list_mixture(z, K, p, target, cap)
        add = {k: v for k, v in new.items() if k not in keys}
        if not add:
            break
        keys.update(add)
    left = 1.0 - float(np.exp(ax.log_q(z, M, K)).sum())                  # untruncated q's mass off the list
    fit_L.keys = keys
    return F, z, dict(rounds=rnd, n_list=len(M), cov=cov, left=left, lz=lz, grew=bool(add))


def listed_kl(z, K, T, lz, target=TARGET, cap=CAP):
    """Listed KL of z on its own list, with a given log Z^ (to compare starts on one footing)."""
    keys, _ = list_mixture(z, K, T.p, target, cap)
    M, lp = rows(keys, T, lz)
    lq = lq_trunc(z, M, K)
    return float(np.exp(lq) @ (lq - lp))


# ------------------------------------------------------------------------------------------------ search and placement
def gain_F(lq, lp, F):
    """ax.add_gain with the current KL F given (at scale it cannot be summed over every set). Check G1."""
    lq = np.asarray(lq, float); lp = np.asarray(lp, float)
    q0 = np.minimum(np.exp(lq), 1 - 1e-12)
    r = q0 * ((lq - lp) - F) / (1 - q0) + np.log1p(-q0)
    a = lp + F - r
    gain = r + np.logaddexp(0.0, a)
    u = np.exp(-np.logaddexp(0.0, -a))
    return np.where(u > q0, np.maximum(gain, 0.0), 0.0), u


def comp_logs(z, K, p):
    th = z[:K * p].reshape(K, p); ph = z[K * p:]
    return -np.logaddexp(0, -th), -np.logaddexp(0, th), ph - logsumexp(ph)


def lq_set(g, la, l1a, lpi):
    g = np.asarray(g, float)
    return float(logsumexp(la @ g + l1a @ (1 - g) + lpi))


def mh_search_f(f, p, g0, A, rng, n_steps=2000):
    """ax.mh_search with the score of a set computed by f(set) when first visited (same proposals, same random draws;
    check L5). Returns dict key -> (set, value) of the scored sets."""
    g = np.asarray(g0).astype(int).copy(); cur = f(g); scored = {key(g): (g.copy(), cur)}
    def pflip(h):
        s = int(h.sum())
        return 1.0 if s == 0 or s == p else 0.5
    for step in range(n_steps):
        S = np.flatnonzero(g == 1); O = np.flatnonzero(g == 0)
        pf = pflip(g); g2 = g.copy()
        if rng.random() < pf:
            j = int(rng.integers(p)); g2[j] ^= 1
            lr = np.log(pflip(g2)) - np.log(pf)
        else:
            j = int(S[rng.integers(len(S))])
            w = A[j, O]; w = w / w.sum() if w.sum() > 0 else np.full(len(O), 1.0 / len(O))
            i = int(rng.choice(len(O), p=w)); l = int(O[i])
            g2[j] = 0; g2[l] = 1
            O2 = np.flatnonzero(g2 == 0); w2 = A[l, O2]
            rev = A[l, j] / w2.sum() if w2.sum() > 0 else 1.0 / len(O2)
            lr = np.log(rev) - np.log(w[i])
        k = key(g2)
        if k in scored:
            new = scored[k][1]
        else:
            new = f(g2); scored[k] = (g2.copy(), new)
        if np.log(rng.random()) < new - cur + lr:
            g, cur = g2, new
    return scored


def lq_on(keys, z, K, p):
    """log q~(set) for the mixture restricted to the list keys: a function of a set (-700 off the list)."""
    la, l1a, lpi = comp_logs(z, K, p)
    M = np.array(list(keys.values()), float)
    lm = logsumexp(M @ la.T + (1 - M) @ l1a.T, axis=0)                     # log of each component's mass on the list
    return lambda g: lq_set(g, la, l1a, lpi - lm) if key(g) in keys else -700.0


def under_covered_L(z, K, T, F, lz, keys, g0, A, rng, n_steps):
    """ax.under_covered without the enumeration: the search runs on log gain, each visited set's gain from its
    probability under q~ (the fit's restricted mixture on its list keys; 0 off the list), its score and the listed KL F
    (all with the same log Z^)."""
    lqf = lq_on(keys, z, K, T.p)
    def lg(g):
        gn, _ = gain_F(lqf(g), T.score(g) - lz, F)
        return float(np.log(max(float(gn), 1e-300)))
    sc = mh_search_f(lg, T.p, g0, A, rng, n_steps)
    g, v = max(sc.values(), key=lambda x: x[1])
    return g, dict(gain=float(np.exp(v)), scored=len(sc), set="-".join(map(str, np.flatnonzero(g))))


def logit_start(g, c):
    return np.where(np.asarray(g) == 1, 1.0, -1.0) * np.log(c / (1 - c))


def place_L(th, w, g, T, target=TARGET, cap=CAP):
    """ax.place on the listed sets: rest KL on the rest's list (plus the set), start KL on that list plus the new
    component's; candidates only the sharpness values whose component can be listed (complete). Returns logits, weight,
    start KL, rest KL, computed fall, sharpness."""
    k, p = th.shape
    lz = T.logZ()
    z_rest = np.concatenate([th.ravel(), np.log(np.maximum(w, 1e-300))])
    keys, _ = list_mixture(z_rest, k, p, target, cap); keys.setdefault(key(g), np.asarray(g, np.uint8))
    M, lp = rows(keys, T, lz); lq = lq_trunc(z_rest, M, k)
    F = float(np.exp(lq) @ (lq - lp))
    lq0 = float(lq_on(keys, z_rest, k, p)(g))
    gain, u = gain_F(lq0, T.score(g) - lz, F); gain, u = float(gain), float(u)
    q0 = min(float(np.exp(lq0)), 1 - 1e-12)
    rho = float(np.clip((u - q0) / (1 - q0), 1e-12, 1 - 1e-12))
    best = None
    for c in SHARP:
        t = logit_start(g, c)
        mc, _, complete = list_component(t, target, cap)
        if not complete and not (c == SHARP[-1] and best is None):
            continue
        kc = dict(keys)
        for row in mc:
            kc.setdefault(row.tobytes(), row)
        Mc, lpc = rows(kc, T, lz)
        lqs = np.logaddexp(lq_trunc(z_rest, Mc, k) + np.log1p(-rho), lq_trunc(np.concatenate([t, [0.0]]), Mc, 1) + np.log(rho))
        Fs = float(np.exp(lqs) @ (lqs - lpc))
        if best is None or Fs < best[2]:
            best = (t, rho, Fs, F, gain, c)
        if Fs <= F - gain / 2:
            break
    return best


def first_start(g, kl_of):
    """Sharpness of the first component on set g: the lowest start KL among the candidates kl_of accepts (kl_of(c)
    returns the start KL, or None if c is not a candidate)."""
    best = None
    for c in SHARP:
        Fs = kl_of(c)
        if Fs is not None and (best is None or Fs < best[1]):
            best = (c, Fs)
    return best


def start_set(th, size=None):
    """Start of a search over sets from one block th of the random vector: size None = the set {th > 0} (about half the
    features; sec. 50.81 on); size m = its m largest entries (sec. 50.108: a set of the prior's expected size)."""
    if size is None:
        return (th > 0).astype(int)
    g = np.zeros(len(th), int); g[np.argsort(-th, kind="stable")[:size]] = 1
    return g


# ------------------------------------------------------------------------------------------------ the two arms
def l_build(z0, K, T, A, rng, n_steps=2000, target=TARGET, cap=CAP, start_size=None):
    """Listed build-up (arm lbuild). start_size: where every search starts (start_set); None = as before sec. 50.108."""
    p = T.p; th0 = z0[:K * p].reshape(K, p)
    sc = mh_search_f(T.score, p, start_set(th0[0], start_size), A, rng, n_steps)
    g, _ = max(sc.values(), key=lambda x: x[1])
    lz = T.logZ()
    def kl_of(c, force=False):
        m, _, complete = list_component(logit_start(g, c), target, cap)
        if not complete and not force:
            return None
        lp = np.array([T.score(r) for r in m]) - lz
        lq = lq_trunc(np.concatenate([logit_start(g, c), [0.0]]), m.astype(float), 1)
        return float(np.exp(lq) @ (lq - lp))
    fs = first_start(g, kl_of)
    if fs is None:                       # sec. 50.108: no sharpness listable within the cap (p in the hundreds): the
        fs = (SHARP[-1], kl_of(SHARP[-1], force=True))     # sharpest on its incomplete list, as place_L's fallback
    c, Fs = fs
    F, z, info = fit_L(np.concatenate([logit_start(g, c), [0.0]]), 1, T, target, cap)
    rec = [dict(F=F, F_start=Fs, sharp=c, set="-".join(map(str, np.flatnonzero(g))), scored_first=len(sc), **info)]
    for k in range(1, K):
        g, r = under_covered_L(z, k, T, F, info["lz"], fit_L.keys, start_set(th0[k], start_size), A, rng, n_steps)
        th = z[:k * p].reshape(k, p); lw = z[k * p:] - logsumexp(z[k * p:])
        t, rho, r["F_start"], r["F_rest"], r["gain_rest"], r["sharp"] = place_L(th, np.exp(lw), g, T, target, cap)
        r["w_start"] = rho
        z1 = np.concatenate([th.ravel(), t, np.maximum(lw + np.log(1 - rho), -39.0), [np.log(rho)]])
        F, z, info = fit_L(z1, k + 1, T, target, cap)
        rec.append(dict(F=F, **r, **info))
    return F, z, rec


def x_build(z0, M, lp, K, A, rng, n_steps=2000):
    """Control arm xbuild0: ax.a2_build(best_w=True) on the full enumeration, the first component started as in
    l_build (best set of a search over the score, sharpness with the lowest start KL, all of SHARP)."""
    p = M.shape[1]; th0 = z0[:K * p].reshape(K, p)
    sc = ax.mh_search(lp, M, (th0[0] > 0).astype(int), A, rng, n_steps)
    i = max(sc, key=lambda j: lp[j])
    def kl_of(c):
        lq = ax.log_q(np.concatenate([logit_start(M[i], c), [0.0]]), M, 1)
        return float(np.exp(lq) @ (lq - lp))
    c, Fs = first_start(M[i], kl_of)
    F, z = ax.a2_run(np.concatenate([logit_start(M[i], c), [0.0]]), M, lp, 1)
    rec = [dict(F=F, F_start=Fs, sharp=c, set="-".join(map(str, np.flatnonzero(M[i]))))]
    for k in range(1, K):                                                   # as ax.a2_build, best_w=True
        i, r = ax.under_covered(z, M, lp, k, (th0[k] > 0).astype(int), A, rng, n_steps)
        th = z[:k * p].reshape(k, p); lw = z[k * p:] - logsumexp(z[k * p:])
        t, rho, r["F_start"], _, _, r["sharp"] = ax.place(th, np.exp(lw), i, M, lp); r["w_start"] = rho
        z1 = np.concatenate([th.ravel(), t, np.maximum(lw + np.log(1 - rho), -39.0), [np.log(rho)]])
        F, z = ax.a2_run(z1, M, lp, k + 1)
        rec.append(dict(F=F, **r))
    return F, z, rec


def run_listed(dataset, seed, K, gsize=3, n_each=5, n_steps=2000, arms=("lbuild", "xbuild0"), ex=None, target=None,
               start_size=None):
    """Both arms from the five random vectors of sec. 50.81 (as ax.run_fw); one search stream per start, the same for
    both arms. Row: exact KL of the chosen start and of every start; for lbuild the listed record.
    Sec. 50.103: ex, target = another target's enumeration and a function returning its fresh Target (a2_factorial.py);
    None = the model above. Sec. 50.108: start_size = l_build's search start (lbuild only)."""
    if dataset in ax.PUBLIC:
        seed, gsize = 0, 1
    Xs, y, sigma, G, cols, rmax = ax.design(dataset, seed, gsize)
    p = Xs.shape[1]; om = 5 / p
    ex = em.exact_posterior(Xs, y, sigma, TAU, om) if ex is None else ex
    M = ex["masks"].astype(float); lp = ex["logprob"]; pex = np.exp(lp)
    rng = np.random.default_rng((50081, seed, len(dataset), gsize))                # as run_fw: the random vectors
    rand = [np.concatenate([rng.normal(0, 2, K * p), np.zeros(K)]) for _ in range(n_each)]
    cum = np.cumsum(np.sort(pex)[::-1])
    nsets = lambda F: int(np.searchsorted(cum, np.exp(-F)) + 1)
    A = np.abs(np.nan_to_num(np.corrcoef(Xs, rowvar=False))); np.fill_diagonal(A, 0.0)
    srng = lambda i: np.random.default_rng((50101, seed, len(dataset), gsize, K, i))
    def exact_kl(z):
        lq = ax.log_q(z, M, K)
        return float(np.exp(lq) @ (lq - lp))
    row = dict(dataset=dataset, seed=seed, K=K, p=p, gsize=gsize, exact_n05=int((pex >= 0.05).sum()),
               topK_mass=float(np.sort(pex)[::-1][:K].sum()), logZ=ex["logZ"])
    recs = {}
    for name in arms:
        T = Target(Xs, y, sigma, TAU, om) if target is None else target()
        t0 = time.perf_counter(); res = []
        for i in range(n_each):
            t1 = time.perf_counter()
            F, z, rc = (l_build(rand[i], K, T, A, srng(i), n_steps, start_size=start_size) if name == "lbuild"
                        else x_build(rand[i], M, lp, K, A, srng(i), n_steps))
            res.append(dict(start=i, F=F, kl=exact_kl(z), sec=round(time.perf_counter() - t1, 2),
                            z=[round(float(v), 6) for v in z], steps=rc))
        if name == "lbuild":
            lz = T.logZ()
            for r in res:
                r["F_listed"] = listed_kl(np.array(r["z"]), K, T, lz)
            pick = min(range(n_each), key=lambda j: res[j]["F_listed"])
            last = [r["steps"][-1] for r in res]
            row.update(lbuild_F_listed=res[pick]["F_listed"], lbuild_logZ_gap=ex["logZ"] - lz, lbuild_n_scored=len(T.cache),
                       lbuild_n_list_max=max(s["n_list"] for r in res for s in r["steps"]),
                       lbuild_left_max=max(s["left"] for r in res for s in r["steps"]),
                       lbuild_cov_min=min(s["cov"] for r in res for s in r["steps"]),
                       lbuild_rounds_max=max(s["rounds"] for r in res for s in r["steps"]),
                       lbuild_grew=sum(s["grew"] for r in res for s in r["steps"]),
                       lbuild_left_final=";".join(f"{s['left']:.1e}" for s in last))
        else:
            pick = min(range(n_each), key=lambda j: res[j]["F"])
        z = np.array(res[pick]["z"]); th = z[:K * p].reshape(K, p); ph = z[K * p:]
        row[f"{name}_kl"] = res[pick]["kl"]
        row[f"{name}_kl_starts"] = ";".join(f"{r['kl']:.4f}" for r in res)
        row[f"{name}_pick"] = pick
        row[f"{name}_kl_bestexact"] = min(r["kl"] for r in res)
        row[f"{name}_first_sharp"] = ";".join(str(r["steps"][0]["sharp"]) for r in res)
        row.update({f"{name}_{k}": v for k, v in ax.support_readout(1 / (1 + np.exp(-th)), ph - logsumexp(ph), G, ex).items()})
        row[f"{name}_sec"] = time.perf_counter() - t0
        row[f"{name}_nsets"] = nsets(res[pick]["kl"])
        recs[name] = res
    return row, recs


# ------------------------------------------------------------------------------------------------ checks
def checks():
    """L1 listed objective = a2_obj on the full enumeration; its gradient on a partial list (finite differences).
    L2 scores = the enumeration (lp + log Z) on every set; log Z^ over all sets = log Z.
    L3 listing of one component = the most probable sets by brute force, in order; mass held correct.
    L5 mh_search_f with the exact scores scores exactly the sets mh_search scores (same random draws).
    G1 gain_F with the exact KL = add_gain on the full enumeration.
    L4 the listed build-up with every set listed reproduces xbuild0 (same sets chosen, KL within 1e-6)."""
    ok = {}
    Xs, y, sigma, G, cols, rmax = ax.design("diabetes", 11, 3)
    p = Xs.shape[1]; om = 5 / p; K = 3
    ex = em.exact_posterior(Xs, y, sigma, TAU, om)
    M = ex["masks"].astype(float); lp = ex["logprob"]
    rng = np.random.default_rng(1)
    z = np.concatenate([rng.normal(0, 2, K * p), rng.normal(0, 1, K)])
    F0, g0 = ax.a2_obj(z, M, lp, K); F1, g1 = a2_obj_L(z, M, lp, K)
    sub = rng.random(len(M)) < 0.3; Ms, lps = M[sub], lp[sub]
    _, gs = a2_obj_L(z, Ms, lps, K); fd = np.empty_like(z); h = 1e-6
    for j in range(len(z)):
        e = np.zeros_like(z); e[j] = h
        fd[j] = (a2_obj_L(z + e, Ms, lps, K)[0] - a2_obj_L(z - e, Ms, lps, K)[0]) / (2 * h)
    d1 = max(abs(F0 - F1), float(np.max(np.abs(g0 - g1)))); d2 = float(np.max(np.abs(fd - gs)) / np.max(np.abs(gs)))
    ok["L1"] = d1 < 1e-10 and d2 < 1e-6
    print(f"L1 listed objective: full list vs a2_obj max |diff| {d1:.1e}; partial list gradient vs finite differences rel {d2:.1e} -> {'pass' if ok['L1'] else 'FAIL'}")
    T = Target(Xs, y, sigma, TAU, om)
    sc = np.array([T.score(g) for g in ex["masks"]])
    d = float(np.max(np.abs(sc - (lp + ex["logZ"])))); dz = abs(T.logZ() - ex["logZ"])
    ok["L2"] = d < 1e-9 and dz < 1e-9
    print(f"L2 scores vs enumeration max |diff| {d:.1e}; log Z {dz:.1e} -> {'pass' if ok['L2'] else 'FAIL'}")
    bad = 0
    from itertools import product
    q = 10; Mq = np.array(list(product([0, 1], repeat=q)), float); pwq = 2 ** np.arange(q)[::-1]
    for trial in range(20):
        th = rng.normal(0, 3, q)
        lqk = ax.log_q(np.concatenate([th, [0.0]]), Mq, 1)
        tgt = float(rng.uniform(0.5, 0.999)); cap = int(rng.integers(5, 200))
        m, mass, _ = list_component(th, tgt, cap)
        codes = m.astype(int) @ pwq; lst = lqk[codes]
        k = list_component.n_heap                                           # the heap part, before the single flips
        top = np.sort(lqk)[::-1][:k]
        okm = (len(set(codes)) == len(m) and abs(mass - float(np.exp(lst).sum())) < 1e-9
               and np.allclose(lst[:k], top, atol=1e-9)
               and (float(np.exp(top).sum()) >= tgt or k == min(cap, 2 ** q)))
        bad += not okm
    ok["L3"] = bad == 0
    print(f"L3 listing vs brute force: {20 - bad}/20 trials -> {'pass' if ok['L3'] else 'FAIL'}")
    A = np.abs(np.nan_to_num(np.corrcoef(Xs, rowvar=False))); np.fill_diagonal(A, 0.0)
    pw = 2 ** np.arange(p)[::-1]; same = 0
    for t in range(5):
        g0_ = (rng.random(p) < 0.3).astype(int)
        s1 = ax.mh_search(lp, M, g0_, A, np.random.default_rng(t), 500)
        s2 = mh_search_f(lambda g: lp[int(np.asarray(g) @ pw)], p, g0_, A, np.random.default_rng(t), 500)
        same += s1 == {int(v[0] @ pw) for v in s2.values()}
    ok["L5"] = same == 5
    print(f"L5 search with scores computed on visit = mh_search: {same}/5 -> {'pass' if ok['L5'] else 'FAIL'}")
    lq = ax.log_q(z, M, K); Fz = float(np.exp(lq) @ (lq - lp))
    ga, ua = ax.add_gain(lq, lp); gb, ub = gain_F(lq, lp, Fz)
    d = max(float(np.max(np.abs(ga - gb))), float(np.max(np.abs(ua - ub))))
    ok["G1"] = d < 1e-12
    print(f"G1 gain with the KL given vs add_gain max |diff| {d:.1e} -> {'pass' if ok['G1'] else 'FAIL'}")
    z0 = np.concatenate([np.random.default_rng(7).normal(0, 2, K * p), np.zeros(K)])
    Fx, zx, rx = x_build(z0, M, lp, K, A, np.random.default_rng(3), 2000)
    T = Target(Xs, y, sigma, TAU, om)
    Fl, zl, rl = l_build(z0, K, T, A, np.random.default_rng(3), 2000, target=2.0, cap=2 ** p + 1)
    lq = ax.log_q(zl, M, K); Fle = float(np.exp(lq) @ (lq - lp))
    sets_x = [r["set"] for r in rx]; sets_l = [r["set"] for r in rl]
    ok["L4"] = sets_x == sets_l and abs(Fx - Fle) < 1e-6 and abs(Fl - Fle) < 1e-9
    print(f"L4 listed build-up with every set listed vs xbuild0: sets {sets_l} vs {sets_x}; KL {Fle:.8f} vs {Fx:.8f} "
          f"(listed value {Fl:.8f}) -> {'pass' if ok['L4'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dataset", choices=["diabetes", "preterm", *ax.PUBLIC])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(11, 21)))
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--group-size", dest="gsize", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=["lbuild", "xbuild0"])
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.check:
        checks(); return
    rows_, trajs = [], {}
    for s in a.seeds:
        r, tr = run_listed(a.dataset, s, a.K, a.gsize, arms=tuple(a.arms))
        rows_.append(r); trajs[str(s)] = tr
        print(f"{a.dataset} seed {s} K {a.K} p {r['p']}: " + " | ".join(
            f"{n} {r[n + '_kl']:.4f} (starts {r[n + '_kl_starts']}) {r[n + '_sec']:.0f}s" for n in tr)
            + (f" | list max {r['lbuild_n_list_max']} left max {r['lbuild_left_max']:.1e} scored {r['lbuild_n_scored']}"
               if "lbuild" in tr else ""), flush=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0].keys()))
            w.writeheader(); w.writerows(rows_)
        with open(a.out[:-4] + ".json", "w") as f:
            json.dump(trajs, f)


if __name__ == "__main__":
    main()
