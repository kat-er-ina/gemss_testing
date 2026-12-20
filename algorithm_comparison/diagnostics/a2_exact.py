"""Plan sec. 50.74: A2 (coefficients integrated out; mixture over supports only) at its exact optimum against the
current GEMSS-pm, on small versions of the battery's regression designs where every support can be enumerated.

Designs  diabetes / preterm, standardised X; core_padding.semi_reg_labels seeds; 15 features = 5 groups of 3 (a planted
         feature and its 2 most correlated other features by |R| on the full X); sigma = true noise s.d. on the
         standardised y; tau 1; inclusion probability fixed at 5/15.
Current  explicit_mix.ExplicitMixture, K 12, battery recipe (init_screened(30), meanfield_multistart(0), 300 iterations).
A2       exact optimum of KL(q(gamma) || p(gamma | y)) over mixtures of K products of Bernoullis (L-BFGS, exact
         gradients over the enumeration), best of 20 starts (10 random, 9 on supports drawn from the exact posterior,
         1 at the current fit's support distribution).
Readout  identical components merged (all parameters within 0.01); live: weight >= 0.01; support: inclusion >= 0.5;
         copy: a live component whose support equals that of a heavier live component.
Usage    a2_exact.py --check                      (C1-C3)
         a2_exact.py --dataset diabetes --seeds 1 2 ... [--K 12] --out x.csv
Sec. 50.79 adds --group-size (4: 20 features) and --n-starts (10: 5 random, 4 posterior, 1 current); best KL per kind
         of start recorded. Inclusion probability 5 / p (= 5 / 15 before).
Sec. 50.81 adds --starts (six kinds of start, 5 each: random; tempered, stages t 0.1 ... 1 on p(gamma | y)^t; the
         tempered fit with the overlap penalty off; a search over feature sets; the current fit (1); exact-posterior
         draws), each kind's best fit read out separately, and --starts-check (T1-T3).
Sec. 50.83 adds --adaptive (the tempering schedule chosen by a rule: from t 0.1, each step the largest that moves the
         target by <= 0.05 nats as seen from the current fit; two paths, whole posterior and prior x likelihood^t;
         same five random vectors as sec. 50.81; --fine adds 0.01-nats arms, --arms picks arms) and --adaptive-check
         (A1-A3). Per-stage record in a .json beside the CSV.
Sec. 50.85 adds --fw (start temperature and search starts: tempering from t 0.03 and 0.3; a build-up that adds one
         component at a time on the set whose added weight lowers the KL most, a Frank-Wolfe step; tempering from 0.1
         followed by moving the lightest component to that set while the KL falls) and --fw-check REF_CSV (F1-F4).
Sec. 50.76 adds K (scarce components: 2, 3, 4) and per design: count of feature sets with exact probability >= 0.05,
         exact probability of the distinct supports of the live components (current, A2), and the top-K probability.
"""
import argparse, csv, os, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "wrappers"))
sys.path.insert(0, HERE)
import explicit_mix as em                                  # noqa: E402

K_DEF, TAU = 12, 1.0


# ------------------------------------------------------------------------------------------------ designs
PUBLIC = ("uscrime", "college", "hitters")                               # sec. 50.98: real responses (public_sets.py)
EXTERNAL = {}                       # sec. 50.105: (dataset, seed) -> design tuple registered by a2_li.py (Li et al.'s problems)


def design(dataset, seed, gsize=3):
    if (dataset, seed) in EXTERNAL:
        return EXTERNAL[(dataset, seed)]
    if dataset in PUBLIC:                                                # no planted groups: every feature its own group
        import public_sets
        Xs, y, sigma, _ = public_sets.load(dataset)
        p = Xs.shape[1]
        return Xs, y, sigma, [[j] for j in range(p)], list(range(p)), []
    import core_padding as cp
    from d_select import real_data
    from sklearn.preprocessing import StandardScaler
    df, _, _ = real_data(dataset)
    X = np.nan_to_num(StandardScaler().fit_transform(df.values.astype(float)))
    R = np.nan_to_num(np.corrcoef(X, rowvar=False))
    y, eff, b = cp.semi_reg_labels(X, dataset, seed)
    y_raw = X[:, eff] @ b + np.random.default_rng((cp.XCODE[dataset], 50053, seed)).normal(0.0, 1.0, X.shape[0])
    sigma = 1.0 / float(y_raw.std())
    ok = X.std(0) > 0
    chosen, groups = [int(e) for e in eff], []
    for e in eff:
        order = np.argsort(-np.abs(R[e]), kind="stable")
        nb = [int(j) for j in order if j != e and ok[j] and j not in chosen][:gsize - 1]
        chosen += nb
        groups.append([int(e)] + nb)
    cols = [c for g in groups for c in g]
    Xs = X[:, cols]
    G = [list(range(gsize * g, gsize * g + gsize)) for g in range(len(groups))]
    rmax = [float(max(abs(R[g[0], h]) for h in g[1:])) for g in groups]
    return Xs, y, sigma, G, cols, rmax


# ------------------------------------------------------------------------------------------------ A2 objective
def a2_obj(z, M, lp, K):
    """KL(q || p) over supports, q = sum_k pi_k prod_j Bern(alpha_kj); z = (logits theta (K, p), log-weights phi).
    Returns value, gradient."""
    p = M.shape[1]
    th = z[:K * p].reshape(K, p); ph = z[K * p:]
    la, l1a = -np.logaddexp(0, -th), -np.logaddexp(0, th)
    lqk = M @ la.T + (1 - M) @ l1a.T                                   # (N, K)
    lpi = ph - logsumexp(ph)
    A = lqk + lpi
    lq = logsumexp(A, axis=1)
    q = np.exp(lq)
    D = lq - lp
    F = float(q @ D)
    Rk = np.exp(A)                                                       # pi_k q_k(gamma)
    RD = Rk.T @ D                                                        # (K,)
    gth = (Rk * D[:, None]).T @ M - np.exp(la) * RD[:, None]
    gph = RD - np.exp(lpi) * F
    return F, np.concatenate([gth.ravel(), gph])


def a2_fit(M, lp, K, starts, maxiter=3000):
    p = M.shape[1]
    bnds = [(-25, 25)] * (K * p) + [(-40, 40)] * K
    best, kind = None, {}
    for tag, z0 in starts:
        r = minimize(a2_obj, z0, args=(M, lp, K), jac=True, method="L-BFGS-B", bounds=bnds,
                     options=dict(maxiter=maxiter, maxfun=4 * maxiter, ftol=1e-13, gtol=1e-9))
        if best is None or r.fun < best[0]:
            best = (float(r.fun), tag, r.x)
        t = tag.rstrip("0123456789"); kind[t] = min(kind.get(t, np.inf), float(r.fun))
    F, tag, z = best
    th = z[:K * p].reshape(K, p); ph = z[K * p:]
    a2_fit.kind = kind                                                  # sec. 50.79: best KL per kind of start
    return F, tag, 1 / (1 + np.exp(-th)), ph - logsumexp(ph)


def a2_starts(M, lp, K, cur_alpha, cur_lw, rng, n_random=10, n_post=9):
    p = M.shape[1]
    out = []
    for i in range(n_random):
        out.append((f"random{i}", np.concatenate([rng.normal(0, 2, K * p), np.zeros(K)])))
    pr = np.exp(lp); pr /= pr.sum()
    for i in range(n_post):
        idx = rng.choice(len(pr), K, p=pr)
        th = np.where(M[idx] == 1, np.log(9.0), -np.log(9.0))
        out.append((f"posterior{i}", np.concatenate([th.ravel(), np.zeros(K)])))
    a = np.clip(cur_alpha, 1e-6, 1 - 1e-6)
    out.append(("current", np.concatenate([np.log(a / (1 - a)).ravel(), np.maximum(cur_lw, -39.0)])))
    return out


# ------------------------------------------------------------------------------------------------ sec. 50.81: starts
T_SCHED = (0.1, 0.2, 0.35, 0.5, 0.7, 1.0)                              # tempering stages: target p(gamma | y)^t


EVALS = [0]                                                             # objective evaluations in a2_run so far (sec. 50.88)
STOP_WINDOW = 10


def a2_run(z0, M, lp, K, maxiter=3000, tol=None):
    """One L-BFGS run of the A2 objective from z0 (the inner step of a2_fit). tol (sec. 50.88): stop once the KL has
    fallen by less than tol nats over the last STOP_WINDOW iterations; None: to full convergence."""
    p = M.shape[1]; tr = []
    def stop(intermediate_result):
        tr.append(float(intermediate_result.fun))
        if len(tr) > STOP_WINDOW and tr[-1 - STOP_WINDOW] - tr[-1] < tol:
            raise StopIteration
    r = minimize(a2_obj, z0, args=(M, lp, K), jac=True, method="L-BFGS-B",
                 bounds=[(-25, 25)] * (K * p) + [(-40, 40)] * K, callback=None if tol is None else stop,
                 options=dict(maxiter=maxiter, maxfun=4 * maxiter, ftol=1e-13, gtol=1e-9))
    EVALS[0] += int(r.nfev)
    return float(r.fun), r.x


def temper_lp(lp, t):
    """log of the normalised p(gamma | y)^t (all log-probabilities, prior included, multiplied by t)."""
    a = t * lp
    return a - logsumexp(a)


def a2_tempered(z0, M, lp, K, sched=T_SCHED):
    """Joint A2 fit through the stages (each warm-started from the previous); returns KL at t = 1."""
    z = z0
    for t in sched:
        F, z = a2_run(z, M, temper_lp(lp, t), K)
    return F, z


def a2_weights(th, ph0, M, lp, K):
    """Weights only (components fixed) under the full mixture KL."""
    p = M.shape[1]
    def f(ph):
        v, g = a2_obj(np.concatenate([th.ravel(), ph]), M, lp, K)
        return v, g[K * p:]
    r = minimize(f, ph0, jac=True, method="L-BFGS-B", bounds=[(-40, 40)] * K,
                 options=dict(maxiter=3000, maxfun=12000, ftol=1e-13, gtol=1e-9))
    return float(r.fun), np.concatenate([th.ravel(), r.x])


def a2_independent(z0, M, lp, K, sched=T_SCHED):
    """The tempered fit with the overlap penalty off: each component fitted alone (K = 1) through the same stages
    from its own part of the same start; then the weights only, under the full mixture KL at t = 1."""
    p = M.shape[1]
    th = z0[:K * p].reshape(K, p).copy()
    for k in range(K):
        zk = np.concatenate([th[k], [0.0]])
        for t in sched:
            _, zk = a2_run(zk, M, temper_lp(lp, t), 1)
        th[k] = zk[:p]
    return a2_weights(th, np.zeros(K), M, lp, K)


def mh_search(lp, M, g0, A, rng, n_steps=2000, visits=None, burn=0):
    """Search over feature sets: Metropolis-Hastings on p(gamma | y) with single flips (add or drop) and swaps (one
    included feature exchanged for an excluded one, chosen in proportion to |correlation|). Uses only the exact score
    of each set it proposes (at battery scale: one small factorisation per set). Returns the scored set indices.
    visits (check T1 only): array counting the chain's state after each step past burn."""
    p = M.shape[1]; pw = 2 ** np.arange(p)[::-1]
    g = g0.astype(int).copy(); cur = lp[int(g @ pw)]; scored = {int(g @ pw)}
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
            lr = np.log(rev) - np.log(w[i])                              # same |S| and swap probability both ways
        idx = int(g2 @ pw); new = lp[idx]; scored.add(idx)
        if np.log(rng.random()) < new - cur + lr:
            g, cur = g2, new
        if visits is not None and step >= burn:
            visits[int(g @ pw)] += 1
    return scored


def substitute_gaps(lp, M, G):
    """At the most probable set S*: for each group with exactly one member a in S* and each other member b,
    both = log p(S* + b) - log p(S*), neither = log p(S* - a) - log p(S*), swap = log p(S* - a + b) - log p(S*).
    path = cost of the cheaper of 'both' / 'neither', over pairs whose swap is within 3 nats (real alternatives)."""
    p = M.shape[1]; pw = 2 ** np.arange(p)[::-1]
    i0 = int(np.argmax(lp)); g = M[i0].astype(int); base = lp[i0]
    both, neither, path = [], [], []
    for B in G:
        inn = [j for j in B if g[j] == 1]
        if len(inn) != 1:
            continue
        a = inn[0]
        gn = g.copy(); gn[a] = 0; dn = lp[int(gn @ pw)] - base; neither.append(dn)
        for b in B:
            if b == a:
                continue
            gb = g.copy(); gb[b] = 1; db = lp[int(gb @ pw)] - base; both.append(db)
            gs = g.copy(); gs[a] = 0; gs[b] = 1; ds = lp[int(gs @ pw)] - base
            if ds >= -3:
                path.append(-max(db, dn))
    med = lambda v: float(np.median(v)) if v else np.nan
    return dict(gap_both_med=med(both), gap_neither_med=med(neither), gap_path_med=med(path), gap_n_alt=len(path))


def run_starts(dataset, seed, K, gsize=3, n_each=5, n_steps=2000):
    """Sec. 50.81: A2 from six kinds of start (5 each; current fit 1), each kind's best fit read out separately."""
    Xs, y, sigma, G, cols, rmax = design(dataset, seed, gsize)
    p = Xs.shape[1]; om = 5 / p
    ex = em.exact_posterior(Xs, y, sigma, TAU, om)
    M = ex["masks"].astype(float); lp = ex["logprob"]; pex = np.exp(lp); pw = 2 ** np.arange(p)[::-1]
    m = em.ExplicitMixture(Xs, y, K=K, sigma=sigma, tau=TAU, omega=om, seed=seed)
    m.init_screened(sweeps=30); m.meanfield_multistart(0); m.fit(n_iter=300, S=256)
    tv = lambda alpha, lw: float(np.mean([0.5 * np.abs(group_probs(alpha, lw, B) - exact_group(ex, B)).sum() for B in G]))
    def live_mass(alpha, keep_, wt_):
        sup = {tuple((alpha[k] >= 0.5).astype(int)) for k, w in zip(keep_, wt_) if w >= 0.01}
        return float(sum(pex[int(np.array(s) @ pw)] for s in sup))
    def readout(alpha, lw):
        live, ncopy, dist = copies(alpha, lw, [alpha])
        keep, wt = merge_identical(lw, [alpha])
        comps = ";".join(f"{w:.3f}:" + "-".join(map(str, np.flatnonzero(alpha[k] >= 0.5)))
                         for k, w in sorted(zip(keep, wt), key=lambda x: -x[1]) if w >= 0.01)
        dup = 1.0 - len({tuple(alpha[k] >= 0.5) for k in range(K)}) / K   # components on an already-used set, unmerged
        return dict(live=live, copies=ncopy, distinct=dist, tv=tv(alpha, lw), mass=live_mass(alpha, keep, wt),
                    dup=dup, comps=comps)
    keepc, wtc = merge_identical(m.lw, [m.alpha, m.mu, m.v])
    c_live, c_copy, c_dist = copies(m.alpha, m.lw, [m.alpha, m.mu, m.v])
    row = dict(dataset=dataset, seed=seed, K=K, p=p, gsize=gsize, exact_n05=int((pex >= 0.05).sum()),
               topK_mass=float(np.sort(pex)[::-1][:K].sum()), cur_kl_gamma=kl_gamma(m.alpha, m.lw, M, lp),
               cur_live=c_live, cur_copies=c_copy, cur_distinct=c_dist, cur_tv=tv(m.alpha, m.lw),
               cur_mass=live_mass(m.alpha, keepc, wtc))
    row.update(substitute_gaps(lp, M, G))
    rng = np.random.default_rng((50081, seed, len(dataset), gsize))
    rand = [np.concatenate([rng.normal(0, 2, K * p), np.zeros(K)]) for _ in range(n_each)]
    post = []
    for _ in range(n_each):
        idx = rng.choice(len(pex), K, p=pex / pex.sum())
        post.append(np.concatenate([np.where(M[idx] == 1, np.log(9.0), -np.log(9.0)).ravel(), np.zeros(K)]))
    a = np.clip(m.alpha, 1e-6, 1 - 1e-6)
    cur = [np.concatenate([np.log(a / (1 - a)).ravel(), np.maximum(m.lw, -39.0)])]
    A = np.abs(np.nan_to_num(np.corrcoef(Xs, rowvar=False))); np.fill_diagonal(A, 0.0)
    g0 = (m.alpha[int(np.argmax(m.lw))] >= 0.5).astype(int)
    srch = []
    for _ in range(n_each):
        sc = sorted(mh_search(lp, M, g0, A, rng, n_steps), key=lambda i: -lp[i])[:K]
        sc += [sc[0]] * (K - len(sc))
        srch.append(np.concatenate([np.where(M[sc] == 1, np.log(9.0), -np.log(9.0)).ravel(), np.zeros(K)]))
    arms = dict(random=(rand, lambda z: a2_run(z, M, lp, K)), tempered=(rand, lambda z: a2_tempered(z, M, lp, K)),
                indep=(rand, lambda z: a2_independent(z, M, lp, K)), search=(srch, lambda z: a2_run(z, M, lp, K)),
                current=(cur, lambda z: a2_run(z, M, lp, K)), posterior=(post, lambda z: a2_run(z, M, lp, K)))
    for name, (zs, fit) in arms.items():
        t0 = time.perf_counter()
        res = [fit(z) for z in zs]
        F, z = min(res, key=lambda r: r[0])
        th = z[:K * p].reshape(K, p); ph = z[K * p:]
        al, lw2 = 1 / (1 + np.exp(-th)), ph - logsumexp(ph)
        row[f"{name}_kl"] = F
        row[f"{name}_kl_starts"] = ";".join(f"{r[0]:.4f}" for r in res)
        row.update({f"{name}_{k}": v for k, v in readout(al, lw2).items()})
        row[f"{name}_sec"] = time.perf_counter() - t0
    return row


def starts_checks():
    """T1: the search's Metropolis-Hastings acceptance is correct (long-run visit frequencies match the exact
    posterior on a 9-feature design, total variation < 0.05). T2: the last tempering stage is the untempered target
    (temper_lp(lp, 1) = lp). T3: the independent fit equals K separate single-component fits plus a weights-only fit
    (objective with the weights' gradient zero at the end)."""
    ok = {}
    Xs, y, sigma, G, cols, _ = design("diabetes", 1)
    Xs, G = Xs[:, :9], G[:3]
    ex = em.exact_posterior(Xs, y, sigma, TAU, 5 / 9)
    M = ex["masks"].astype(float); lp = ex["logprob"]; p = 9; pw = 2 ** np.arange(p)[::-1]
    A = np.abs(np.corrcoef(Xs, rowvar=False)); np.fill_diagonal(A, 0.0)
    cnt = np.zeros(len(lp))
    mh_search(lp, M, np.zeros(p, int), A, np.random.default_rng(1), 200000, visits=cnt, burn=2000)
    tvd = 0.5 * float(np.abs(cnt / cnt.sum() - np.exp(lp)).sum())
    ok["T1"] = tvd < 0.05
    print(f"T1 search acceptance: visit frequencies vs exact posterior, total variation {tvd:.3f} (< 0.05) -> "
          f"{'pass' if ok['T1'] else 'FAIL'}")
    d = float(np.max(np.abs(temper_lp(lp, 1.0) - lp)))
    ok["T2"] = d < 1e-10
    print(f"T2 temper_lp(lp, 1) = lp: max |diff| {d:.1e} -> {'pass' if ok['T2'] else 'FAIL'}")
    K = 3; z0 = np.concatenate([np.random.default_rng(3).normal(0, 2, K * p), np.zeros(K)])
    F, z = a2_independent(z0, M, lp, K)
    gph = a2_obj(z, M, lp, K)[1][K * p:]
    th = z[:K * p].reshape(K, p); sep = []
    for k in range(K):
        zk = np.concatenate([z0[k * p:(k + 1) * p], [0.0]])
        for t in T_SCHED:
            _, zk = a2_run(zk, M, temper_lp(lp, t), 1)
        sep.append(float(np.max(np.abs(zk[:p] - th[k]))))
    ok["T3"] = max(sep) < 1e-12 and float(np.max(np.abs(gph))) < 1e-5 and abs(F - a2_obj(z, M, lp, K)[0]) < 1e-12
    print(f"T3 independent fit: components vs separate fits max |diff| {max(sep):.1e}; weights' gradient "
          f"{float(np.max(np.abs(gph))):.1e} -> {'pass' if ok['T3'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


# ------------------------------------------------------------------------------------------------ sec. 50.83: rule-based schedule
T0, STEP_NATS, MAX_STAGES = 0.1, 0.05, 200      # start temperature (kept from sec. 50.81), allowed change per stage


def log_q(z, M, K):
    """log q(gamma) of the A2 mixture on every enumerated set."""
    p = M.shape[1]
    th = z[:K * p].reshape(K, p); ph = z[K * p:]
    la, l1a = -np.logaddexp(0, -th), -np.logaddexp(0, th)
    return logsumexp(M @ la.T + (1 - M) @ l1a.T + (ph - logsumexp(ph)), axis=1)


def reweight_kl(lq, ell, d):
    """KL(q_d || q) in nats, q_d proportional to q exp(d ell): how far the next target moves the fit, seen from q."""
    a = d * ell
    lz = logsumexp(lq + a)
    return float(np.exp(lq + a - lz) @ a - lz)


def next_t(lq, ell, t, nats=STEP_NATS):
    """Largest step d <= 1 - t with reweight_kl <= nats (bisection; the KL rises with d). Returns t + d."""
    ell = ell - np.exp(lq) @ ell                                           # centring: the KL is unchanged, rounding safer
    hi = 1.0 - t
    if reweight_kl(lq, ell, hi) <= nats:
        return 1.0
    lo = 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if reweight_kl(lq, ell, mid) <= nats:
            lo = mid
        else:
            hi = mid
    return t + lo


def temper_path(lp, M, om, kind):
    """'whole': target p(gamma | y)^t (prior included, as sec. 50.81); 'lik': prior x likelihood^t (prior kept).
    Returns target(t) (normalised log-probabilities) and ell = d log target / dt up to a constant."""
    if kind == "whole":
        return (lambda t: temper_lp(lp, t)), lp
    s = M.sum(1); lpr = s * np.log(om) + (M.shape[1] - s) * np.log1p(-om)
    ll = lp - lpr
    def tgt(t):
        a = lpr + t * ll
        return a - logsumexp(a)
    return tgt, ll


def stage_record(z, M, K, G, t, F):
    """Per stage: t, KL to that stage's target, distinct live sets, weight on sets holding two members of one group."""
    p = M.shape[1]
    th = z[:K * p].reshape(K, p); ph = z[K * p:]
    al, lw = 1 / (1 + np.exp(-th)), ph - logsumexp(ph)
    _, _, dist = copies(al, lw, [al])
    S = al >= 0.5
    both = float(sum(np.exp(lw[k]) for k in range(K) if any(S[k, B].sum() >= 2 for B in G)))
    return dict(t=round(float(t), 6), F=round(F, 6), distinct=int(dist), both=round(both, 4))


def a2_adaptive(z0, M, lp, K, tgt, ell, G, nats=STEP_NATS, t0=T0, max_stages=MAX_STAGES, tol=None):
    """Joint A2 fit along the path, each step the largest that moves the target by <= nats as seen from the current
    fit (warm-started). tol (sec. 50.88): early stopping of every stage before t = 1 (a2_run). Returns KL to p(gamma | y) at t = 1, z, the per-stage record, and whether the cap was hit."""
    t, z, traj, capped = t0, z0, [], False
    while True:
        F, z = a2_run(z, M, tgt(t), K, tol=tol if t < 1.0 else None)
        traj.append(stage_record(z, M, K, G, t, F))
        if t >= 1.0:
            break
        if len(traj) >= max_stages - 1:
            t, capped = 1.0, True
            continue
        t = next_t(log_q(z, M, K), ell, t, nats)
    return a2_obj(z, M, lp, K)[0], z, traj, capped


def run_adaptive(dataset, seed, K, gsize=3, fine=False, n_each=5, only=None):
    """Sec. 50.83: the rule-based schedule on both paths, from the same five random vectors as sec. 50.81."""
    Xs, y, sigma, G, cols, rmax = design(dataset, seed, gsize)
    p = Xs.shape[1]; om = 5 / p
    ex = em.exact_posterior(Xs, y, sigma, TAU, om)
    M = ex["masks"].astype(float); lp = ex["logprob"]; pex = np.exp(lp); pw = 2 ** np.arange(p)[::-1]
    rng = np.random.default_rng((50081, seed, len(dataset), gsize))            # as run_starts: the random vectors first
    rand = [np.concatenate([rng.normal(0, 2, K * p), np.zeros(K)]) for _ in range(n_each)]
    tv = lambda alpha, lw: float(np.mean([0.5 * np.abs(group_probs(alpha, lw, B) - exact_group(ex, B)).sum() for B in G]))
    def readout(alpha, lw):                                                     # as run_starts
        live, ncopy, dist = copies(alpha, lw, [alpha])
        keep, wt = merge_identical(lw, [alpha])
        comps = ";".join(f"{w:.3f}:" + "-".join(map(str, np.flatnonzero(alpha[k] >= 0.5)))
                         for k, w in sorted(zip(keep, wt), key=lambda x: -x[1]) if w >= 0.01)
        sup = {tuple((alpha[k] >= 0.5).astype(int)) for k, w in zip(keep, wt) if w >= 0.01}
        dup = 1.0 - len({tuple(alpha[k] >= 0.5) for k in range(K)}) / K
        return dict(live=live, copies=ncopy, distinct=dist, tv=tv(alpha, lw),
                    mass=float(sum(pex[int(np.array(s) @ pw)] for s in sup)), dup=dup, comps=comps)
    row = dict(dataset=dataset, seed=seed, K=K, p=p, gsize=gsize, exact_n05=int((pex >= 0.05).sum()),
               topK_mass=float(np.sort(pex)[::-1][:K].sum()))
    arms = [("whole", "whole", STEP_NATS), ("lik", "lik", STEP_NATS)]
    if fine:
        arms += [("whole_fine", "whole", 0.01), ("lik_fine", "lik", 0.01)]
    if only:
        arms = [x for x in arms if x[0] in only]
    trajs = {}
    for name, kind, nats in arms:
        tgt, ell = temper_path(lp, M, om, kind)
        t0 = time.perf_counter()
        res = [a2_adaptive(z, M, lp, K, tgt, ell, G, nats) for z in rand]
        F, z, traj, _ = min(res, key=lambda r: r[0])
        th = z[:K * p].reshape(K, p); ph = z[K * p:]
        al, lw2 = 1 / (1 + np.exp(-th)), ph - logsumexp(ph)
        row[f"{name}_kl"] = F
        row[f"{name}_kl_starts"] = ";".join(f"{r[0]:.4f}" for r in res)
        row.update({f"{name}_{k}": v for k, v in readout(al, lw2).items()})
        row[f"{name}_both"] = traj[-1]["both"]
        row[f"{name}_stages"] = ";".join(str(len(r[2])) for r in res)
        row[f"{name}_capped"] = int(sum(r[3] for r in res))
        row[f"{name}_sec"] = time.perf_counter() - t0
        trajs[name] = [r[2] for r in res]
    return row, trajs


def adaptive_checks(ref_csv):
    """A1: the step rule. The KL computed by reweight_kl equals a direct computation, the chosen step meets the
    allowed change exactly (or reaches t = 1 within it), and for small steps the KL is half the step squared times the
    variance under the fit. A2: both paths end at the untempered target. A3: the five random vectors and the
    hand schedule reproduce sec. 50.81's tempered fits (diabetes 1, 15 features, K 2, from ref_csv)."""
    import pandas as pd
    ok = {}
    Xs, y, sigma, G, cols, _ = design("diabetes", 1)
    Xs, G = Xs[:, :9], G[:3]
    om = 5 / 9
    ex = em.exact_posterior(Xs, y, sigma, TAU, om)
    M = ex["masks"].astype(float); lp = ex["logprob"]; p, K = 9, 3
    z = np.concatenate([np.random.default_rng(4).normal(0, 2, K * p), np.random.default_rng(5).normal(0, 1, K)])
    lq = log_q(z, M, K); q = np.exp(lq)
    errs, hits, ratios = [], [], []
    for kind in ("whole", "lik"):
        tgt, ell = temper_path(lp, M, om, kind)
        for d in (1e-3, 0.02, 0.2):
            qd = q * np.exp(d * (ell - ell.max())); qd /= qd.sum()
            direct = float(np.sum(qd[qd > 0] * (np.log(qd[qd > 0]) - lq[qd > 0])))
            errs.append(abs(direct - reweight_kl(lq, ell - q @ ell, d)))
        for t in (0.1, 0.3, 0.6):
            t2 = next_t(lq, ell, t, STEP_NATS)
            kl = reweight_kl(lq, ell - q @ ell, t2 - t)
            hits.append(abs(kl - STEP_NATS) if t2 < 1.0 else max(0.0, kl - STEP_NATS))
        var = float(q @ (ell - q @ ell) ** 2); d = 1e-5
        ratios.append(reweight_kl(lq, ell - q @ ell, d) / (0.5 * d * d * var))
    ok["A1"] = max(errs) < 1e-9 and max(hits) < 1e-9 and max(abs(r - 1) for r in ratios) < 1e-2
    print(f"A1 step rule: KL vs direct max |diff| {max(errs):.1e}; chosen step vs allowed change max |diff| "
          f"{max(hits):.1e}; small-step KL / (step^2 var / 2) {', '.join(f'{r:.4f}' for r in ratios)} -> "
          f"{'pass' if ok['A1'] else 'FAIL'}")
    dmax = max(float(np.max(np.abs(temper_path(lp, M, om, k)[0](1.0) - lp))) for k in ("whole", "lik"))
    ok["A2"] = dmax < 1e-10
    print(f"A2 both paths at t = 1 equal the target: max |diff| {dmax:.1e} -> {'pass' if ok['A2'] else 'FAIL'}")
    ref = pd.read_csv(ref_csv)
    ref = ref[(ref.dataset == "diabetes") & (ref.seed == 1)].iloc[0]
    Xs, y, sigma, G, cols, _ = design("diabetes", 1, 3)
    p = Xs.shape[1]; om = 5 / p; K = int(ref.K)
    ex = em.exact_posterior(Xs, y, sigma, TAU, om)
    M = ex["masks"].astype(float); lp = ex["logprob"]
    rng = np.random.default_rng((50081, 1, len("diabetes"), 3))
    rand = [np.concatenate([rng.normal(0, 2, K * p), np.zeros(K)]) for _ in range(5)]
    got = ";".join(f"{a2_tempered(z, M, lp, K)[0]:.4f}" for z in rand)
    ok["A3"] = got == ref.tempered_kl_starts
    print(f"A3 sec. 50.81 tempered fits reproduced (K {K}): {got} vs {ref.tempered_kl_starts} -> "
          f"{'pass' if ok['A3'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


# ------------------------------------------------------------------------------------------------ sec. 50.85: start temperature, search starts
LOG9 = float(np.log(9.0))                                                # components placed on a set: inclusion 0.9 / 0.1 (as sec. 50.81)


def add_gain(lq, lp):
    """For every set: how far KL(q || p) falls if weight is moved onto that set alone, at the best amount (a
    Frank-Wolfe step with exact line search). With q0 = q(set), F = KL(q || p), L = log q0 - log p(set):
    A = F - r, r = q0 (L - F) / (1 - q0) + log(1 - q0); gain = r + log(1 + p(set) e^A), best new mass
    u = p e^A / (1 + p e^A). Zero where the best mass is not above q0 (covered). Unchanged if p is unnormalised.
    Returns gain, u."""
    q0 = np.minimum(np.exp(lq), 1 - 1e-12)
    F = float(np.exp(lq) @ (lq - lp))
    r = q0 * ((lq - lp) - F) / (1 - q0) + np.log1p(-q0)
    a = lp + F - r
    gain = r + np.logaddexp(0.0, a)
    u = np.exp(-np.logaddexp(0.0, -a))
    return np.where(u > q0, np.maximum(gain, 0.0), 0.0), u


def under_covered(z, M, lp, K, g0, A, rng, n_steps):
    """The set with the largest add_gain among those scored by a search (mh_search run on log gain, so sets are visited
    in proportion to their gain). Record: did the search find the exact best set; gains; probabilities under p and q."""
    lq = log_q(z, M, K)
    gain, _ = add_gain(lq, lp)
    sc = np.fromiter(mh_search(np.log(np.maximum(gain, 1e-300)), M, g0, A, rng, n_steps), int)
    i = int(sc[np.argmax(gain[sc])]); j = int(np.argmax(gain))
    return i, dict(exact=bool(gain[i] >= gain[j] - 1e-12), gain=float(gain[i]), gain_max=float(gain[j]),
                   p=float(np.exp(lp[i])), q=float(np.exp(lq[i])), scored=int(len(sc)),
                   set="-".join(map(str, np.flatnonzero(M[i]))))


SHARP = (0.9, 0.99, 0.999, 0.9999)                                       # sec. 50.91: inclusion of a placed component


def place(th, w, i, M, lp):
    """Sec. 50.91: where a component put on set i starts, given the rest of the mixture (logits th, weights w summing to
    1): its logits and its weight. Weight: the best one for a component that is exactly the set (add_gain). Sharpness:
    the softest of SHARP whose start has at least half of the computed fall below the rest's KL (the lowest start if
    none has), so the refit, which never goes up, cannot lose the step. Returns logits, weight, start KL, rest's KL,
    computed fall, sharpness."""
    k, p = th.shape
    lq = log_q(np.concatenate([th.ravel(), np.log(np.maximum(w, 1e-300))]), M, k)
    gain, u = add_gain(lq, lp); F = float(np.exp(lq) @ (lq - lp)); q0 = float(np.exp(lq[i]))
    rho = float(np.clip((u[i] - q0) / (1 - q0), 1e-12, 1 - 1e-12))
    best = None
    for c in SHARP:
        t = np.where(M[i] == 1, 1.0, -1.0) * np.log(c / (1 - c))
        lqs = np.logaddexp(lq + np.log1p(-rho), log_q(np.concatenate([t, [0.0]]), M, 1) + np.log(rho))
        Fs = float(np.exp(lqs) @ (lqs - lp))
        if best is None or Fs < best[2]:
            best = (t, rho, Fs, F, float(gain[i]), c)
        if Fs <= F - gain[i] / 2:
            break
    return best


def a2_build(z0, M, lp, K, A, rng, n_steps=2000, best_w=False):
    """Build-up: one component fitted from the first block of the random vector; then K - 1 times: a component on the
    under-covered set found by the search (started at the set {theta > 0} of the next block), weight 1 / (k + 1), and
    the whole mixture refitted. best_w (sec. 50.91): weight and sharpness from place()."""
    p = M.shape[1]; th0 = z0[:K * p].reshape(K, p)
    F, z = a2_run(np.concatenate([th0[0], [0.0]]), M, lp, 1)
    rec = [dict(F=F)]
    for k in range(1, K):
        i, r = under_covered(z, M, lp, k, (th0[k] > 0).astype(int), A, rng, n_steps)
        th = z[:k * p].reshape(k, p); lw = z[k * p:] - logsumexp(z[k * p:])
        t, rho = np.where(M[i] == 1, LOG9, -LOG9), 1 / (k + 1)
        if best_w:
            t, rho, r["F_start"], _, _, r["sharp"] = place(th, np.exp(lw), i, M, lp); r["w_start"] = rho
        z1 = np.concatenate([th.ravel(), t, np.maximum(lw + np.log(1 - rho), -39.0), [np.log(rho)]])
        F, z = a2_run(z1, M, lp, k + 1)
        rec.append(dict(F=F, **r))
    return F, z, rec


def a2_repair(F, z, M, lp, K, A, rng, n_steps=2000, tol=1e-6, best_w=False):
    """Repair of a finished fit: the lightest component (one merged into an identical heavier one counts as weight 0)
    is moved to the under-covered set, weight 1 / K, and the whole mixture refitted; kept only if the KL falls by more
    than tol. Stops at the first move that is not kept, at most K moves. best_w (sec. 50.91): weight and sharpness from
    place(), given the mixture without the moved component."""
    p = M.shape[1]; rec = []
    for _ in range(K):
        th = z[:K * p].reshape(K, p).copy(); lw = z[K * p:] - logsumexp(z[K * p:])
        al = 1 / (1 + np.exp(-th))
        keep, wt = merge_identical(lw, [al])
        w = np.zeros(K); w[keep] = wt
        s = int(np.argmin(w))
        i, r = under_covered(z, M, lp, K, (al[s] >= 0.5).astype(int), A, rng, n_steps)
        oth = np.arange(K) != s
        if best_w:
            th[s], rho, r["F_start"], r["F_rest"], r["gain_rest"], r["sharp"] = place(th[oth], w[oth] / w[oth].sum(), i, M, lp)
            r["w_start"] = rho
        else:
            th[s] = np.where(M[i] == 1, LOG9, -LOG9); rho = 1 / K
        w[oth] *= (1 - rho) / w[oth].sum(); w[s] = rho
        F2, z2 = a2_run(np.concatenate([th.ravel(), np.maximum(np.log(np.maximum(w, 1e-300)), -39.0)]), M, lp, K)
        kept = bool(F2 < F - tol)
        rec.append(dict(F0=F, F=F2, kept=kept, moved_weight=float(np.exp(lw[s])), **r))
        if not kept:
            break
        F, z = F2, z2
    return F, z, rec


def run_fw(dataset, seed, K, gsize=3, n_each=5, only=None, n_steps=2000, which=None, ex=None):
    """Sec. 50.85: tempering from t 0.03 and 0.3; build-up; tempering from 0.1 then repair. Same five random vectors as
    sec. 50.81. The tempered fits before repair are sec. 50.83's 'whole' arm (repair_kl_before: a check).
    Sec. 50.87: brep = build-up then repair (no tempering; before repair it is the 'build' arm, same search draws).
    which: run only these starts (0-4); the analysis joins the parts of a fit.
    Sec. 50.88: early3, early4 = repair with every temperature before t = 1 stopped early (tolerance 1e-3, 1e-4 nats).
    Sec. 50.91: brepw, early4w = brep, early4 with every placed component started at its best weight (place()).
    Sec. 50.98: post = started from draws of the exact posterior (reference only; the draws of sec. 50.81); buildw =
    brepw before its repair step, read out and timed separately; <arm>_nsets = number of single feature sets (the most
    probable ones) whose best weighted list has a KL no larger than the arm's.
    Sec. 50.103: ex = another target's enumeration (a2_factorial.py); None = the model above."""
    if dataset in PUBLIC:
        seed, gsize = 0, 1
    Xs, y, sigma, G, cols, rmax = design(dataset, seed, gsize)
    p = Xs.shape[1]; om = 5 / p
    ex = em.exact_posterior(Xs, y, sigma, TAU, om) if ex is None else ex
    M = ex["masks"].astype(float); lp = ex["logprob"]; pex = np.exp(lp)
    rng = np.random.default_rng((50081, seed, len(dataset), gsize))            # as run_starts: the random vectors first
    rand = [np.concatenate([rng.normal(0, 2, K * p), np.zeros(K)]) for _ in range(n_each)]
    post = []
    for _ in range(n_each):                                                    # as run_starts: continues the same stream
        idx = rng.choice(len(pex), K, p=pex / pex.sum())
        post.append(np.concatenate([np.where(M[idx] == 1, LOG9, -LOG9).ravel(), np.zeros(K)]))
    cum = np.cumsum(np.sort(pex)[::-1])
    nsets = lambda F: int(np.searchsorted(cum, np.exp(-F)) + 1)
    A = np.abs(np.nan_to_num(np.corrcoef(Xs, rowvar=False))); np.fill_diagonal(A, 0.0)
    tgt, ell = temper_path(lp, M, om, "whole")
    srng = lambda arm, i: np.random.default_rng((50085, seed, len(dataset), gsize, K, arm, i))
    def temper(t0):
        def f(i, z0):
            F, z, traj, _ = a2_adaptive(z0, M, lp, K, tgt, ell, G, t0=t0)
            return F, z, dict(stages=traj)
        return f
    def build(i, z0):
        F, z, rec = a2_build(z0, M, lp, K, A, srng(1, i), n_steps)
        return F, z, dict(steps=rec)
    def repair_tol(tol, best_w=False):
        def f(i, z0):
            e0 = EVALS[0]
            F0, z, traj, _ = a2_adaptive(z0, M, lp, K, tgt, ell, G, tol=tol)
            e1 = EVALS[0]
            F, z, rec = a2_repair(F0, z, M, lp, K, A, srng(2, i), n_steps, best_w=best_w)
            return F, z, dict(before=F0, steps=rec, stages=len(traj), ev_temper=e1 - e0, ev_repair=EVALS[0] - e1)
        return f
    def build_repair(best_w=False):
        def f(i, z0):
            t0 = time.perf_counter()
            F0, zb, rec0 = a2_build(z0, M, lp, K, A, srng(1, i), n_steps, best_w)
            tb = time.perf_counter() - t0
            F, z, rec = a2_repair(F0, zb, M, lp, K, A, srng(3, i), n_steps, best_w=best_w)
            return F, z, dict(before=F0, build=rec0, steps=rec, sec_build=round(tb, 1), z_build=[round(float(v), 5) for v in zb])
        return f
    which = list(range(n_each)) if which is None else list(which)
    row = dict(dataset=dataset, seed=seed, K=K, p=p, gsize=gsize, exact_n05=int((pex >= 0.05).sum()),
               topK_mass=float(np.sort(pex)[::-1][:K].sum()), starts=";".join(map(str, which)))
    recs = {}
    for name, fit in dict(t003=temper(0.03), t03=temper(0.3), build=build, repair=repair_tol(None),
                          brep=build_repair(), early3=repair_tol(1e-3), early4=repair_tol(1e-4),
                          brepw=build_repair(True), early4w=repair_tol(1e-4, True),
                          post=lambda i, z0: (*a2_run(post[i], M, lp, K)[:2], {})).items():
        if name not in (only or ("t003", "t03", "build", "repair")):
            continue
        t0 = time.perf_counter()
        res = []
        for i in which:
            t1 = time.perf_counter(); F, z, rc = fit(i, rand[i])
            res.append((F, z, dict(start=i, sec=round(time.perf_counter() - t1, 1), z=[round(float(v), 5) for v in z], **rc)))
        F, z, _ = min(res, key=lambda r: r[0])
        th = z[:K * p].reshape(K, p); ph = z[K * p:]
        row[f"{name}_kl"] = F
        row[f"{name}_kl_starts"] = ";".join(f"{r[0]:.4f}" for r in res)
        row.update({f"{name}_{k}": v for k, v in
                    support_readout(1 / (1 + np.exp(-th)), ph - logsumexp(ph), G, ex).items()})
        if name in ("repair", "brep", "early3", "early4", "brepw", "early4w"):
            row[f"{name}_kl_before"] = ";".join(f"{r[2]['before']:.4f}" for r in res)
        row[f"{name}_sec"] = time.perf_counter() - t0
        row[f"{name}_nsets"] = nsets(F)
        if name == "brepw":
            b = min((r[2] for r in res), key=lambda c: c["before"]); zb = np.array(b["z_build"])
            row["buildw_kl"], row["buildw_kl_starts"] = b["before"], row["brepw_kl_before"]
            row.update({f"buildw_{k}": v for k, v in support_readout(1 / (1 + np.exp(-zb[:K * p].reshape(K, p))),
                                                                     zb[K * p:] - logsumexp(zb[K * p:]), G, ex).items()})
            row["buildw_sec"] = float(sum(r[2]["sec_build"] for r in res)); row["buildw_nsets"] = nsets(b["before"])
        recs[name] = [r[2] for r in res]
    return row, recs


def early_checks():
    """S1: with a tolerance that can never be met (-1) the early-stopping code returns exactly the full-convergence path.
    S2: a stopped run returns the objective at the returned point, and the stopping rule holds there but not one
    iteration earlier. S3: the last stage (t = 1) runs to full convergence: projected gradient as small as without."""
    ok = {}
    Xs, y, sigma, G, cols, _ = design("diabetes", 1); Xs, G = Xs[:, :9], G[:3]; om = 5 / 9
    ex = em.exact_posterior(Xs, y, sigma, TAU, om)
    M = ex["masks"].astype(float); lp = ex["logprob"]; p, K = 9, 3
    z0 = np.concatenate([np.random.default_rng(4).normal(0, 2, K * p), np.zeros(K)])
    tgt, ell = temper_path(lp, M, om, "whole")
    a, b = (a2_adaptive(z0, M, lp, K, tgt, ell, G, tol=t) for t in (None, -1.0))
    ok["S1"] = a[0] == b[0] and np.array_equal(a[1], b[1])
    print(f"S1 tolerance never met = full convergence: {a[0]:.6f} vs {b[0]:.6f} -> {'pass' if ok['S1'] else 'FAIL'}")
    T = tgt(0.1); F, z = a2_run(z0, M, T, K, tol=1e-3)
    tr = []
    minimize(a2_obj, z0, args=(M, T, K), jac=True, method="L-BFGS-B", bounds=[(-25, 25)] * (K * p) + [(-40, 40)] * K,
             callback=lambda intermediate_result: tr.append(float(intermediate_result.fun)),
             options=dict(maxiter=3000, maxfun=12000, ftol=1e-13, gtol=1e-9))
    n = next(i for i in range(STOP_WINDOW, len(tr)) if tr[i - STOP_WINDOW] - tr[i] < 1e-3)
    ok["S2"] = abs(a2_obj(z, M, T, K)[0] - F) < 1e-12 and abs(tr[n] - F) < 1e-12
    print(f"S2 stopped after iteration {n + 1} of {len(tr)}: KL {F:.6f} vs {tr[n]:.6f} there, {tr[-1]:.6f} converged -> "
          f"{'pass' if ok['S2'] else 'FAIL'}")
    c = a2_adaptive(z0, M, lp, K, tgt, ell, G, tol=1e-3)
    pg = []
    for r in (a, c):
        x = r[1]; g = a2_obj(x, M, lp, K)[1]; lim = np.r_[np.full(K * p, 25.0), np.full(K, 40.0)]
        pg.append(float(np.max(np.abs(np.clip(x - g, -lim, lim) - x))))
    ok["S3"] = pg[1] < max(10 * pg[0], 1e-5)
    print(f"S3 projected gradient at t = 1: full {pg[0]:.1e}, early {pg[1]:.1e} -> {'pass' if ok['S3'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


def place_checks():
    """W1: for an unused component, place() starts below the old KL by at least half of the computed fall, on mixtures
    stopped at different points (9 features). W2: the start KL it reports is the objective of the assembled mixture.
    W3: on the fit that showed the flaw at 15 features (preterm 6, K 2) the added component is no longer dropped."""
    ok = {}
    Xs, y, sigma, G, cols, _ = design("diabetes", 1)
    ex = em.exact_posterior(Xs[:, :9], y, sigma, TAU, 5 / 9)
    M = ex["masks"].astype(float); lp = ex["logprob"]; p, K = 9, 2
    r = np.random.default_rng(9); bad, err, n = 0, 0.0, 0
    for rep in range(8):
        z = np.concatenate([r.normal(0, 2, K * p), r.normal(0, 1, K)])
        for tol in (1.0, 1e-2, None):
            _, zz = a2_run(z, M, lp, K, tol=tol)
            th = zz[:K * p].reshape(K, p); w = np.exp(zz[K * p:] - logsumexp(zz[K * p:]))
            gain, _ = add_gain(log_q(zz, M, K), lp)
            for i in np.argsort(-gain)[[0, 1, 5, 20]]:
                if gain[i] < 1e-6:
                    continue
                t, rho, Fs, F, g, c = place(th, w, i, M, lp); n += 1
                bad += int(Fs > F - g / 2)
                za = np.concatenate([th.ravel(), t, np.log(np.maximum(w, 1e-17)) + np.log1p(-rho), [np.log(rho)]])
                err = max(err, abs(a2_obj(za, M, lp, K + 1)[0] - Fs))
    ok["W1"] = bad == 0 and n > 50; ok["W2"] = err < 1e-9
    print(f"W1 starts at least half the computed fall below the old KL: {n - bad} of {n} -> {'pass' if ok['W1'] else 'FAIL'}")
    print(f"W2 reported start KL = objective there: max |diff| {err:.1e} -> {'pass' if ok['W2'] else 'FAIL'}")
    row, rec = run_fw("preterm", 6, 2, 3, only=("brep", "brepw"), which=[0])
    b = rec["brepw"][0]["build"]
    ok["W3"] = b[0]["F"] - b[1]["F"] >= b[1]["gain"] / 2
    print(f"W3 preterm 6, K 2: adding the second component lowers the KL by {b[0]['F'] - b[1]['F']:.4f} (computed "
          f"{b[1]['gain']:.4f}, start weight {b[1]['w_start']:.3f}, sharpness {b[1]['sharp']}); final {row['brepw_kl']:.4f} vs "
          f"{row['brep_kl']:.4f} with fixed weights -> {'pass' if ok['W3'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


def fw_checks(ref_csv):
    """F1: add_gain equals a direct numerical minimisation of the KL over the mass moved to the set, also when p is
    unnormalised. F2: the search on log gain finds the exact best set on a 9-feature design from 20 starts (>= 18).
    F3: tempering from t 0.1 reproduces sec. 50.83's whole arm (diabetes 1, K 2, from ref_csv). F4: the repair never
    returns a higher KL than it was given, and its returned KL is the objective at the returned point."""
    import pandas as pd
    from scipy.optimize import minimize_scalar
    ok = {}
    Xs, y, sigma, G, cols, _ = design("diabetes", 1)
    ex = em.exact_posterior(Xs[:, :9], y, sigma, TAU, 5 / 9)
    M = ex["masks"].astype(float); lp = ex["logprob"]; p, K = 9, 2
    A = np.abs(np.corrcoef(Xs[:, :9], rowvar=False)); np.fill_diagonal(A, 0.0)
    r = np.random.default_rng(6)
    z = np.concatenate([r.normal(0, 2, K * p), [0.0, -1.0]])
    Fz, zf = a2_run(z, M, lp, K)
    err, err_u, ncov = [], [], 0
    for zz in (z, zf):
        lq = log_q(zz, M, K); q = np.exp(lq); F = float(q @ (lq - lp)); gain, _ = add_gain(lq, lp)
        err_u.append(float(np.max(np.abs(add_gain(lq, lp + 3.7)[0] - gain))))
        for i in list(np.argsort(-lp)[:15]) + list(r.choice(len(lp), 15, replace=False)):
            rest = np.arange(len(lp)) != i
            def kl(u):
                lqr = lq[rest] + np.log1p(-u) - np.log1p(-q[i])
                return float(u * (np.log(u) - lp[i]) + np.exp(lqr) @ (lqr - lp[rest]))
            o = minimize_scalar(kl, bounds=(q[i], 1 - 1e-9), method="bounded", options=dict(xatol=1e-12))
            err.append(abs(max(F - o.fun, 0.0) - gain[i])); ncov += int(gain[i] == 0)
    ok["F1"] = max(err) < 1e-6 and max(err_u) < 1e-9
    print(f"F1 gain vs direct minimisation, 60 sets ({ncov} covered): max |diff| {max(err):.1e}; unnormalised p "
          f"{max(err_u):.1e} -> {'pass' if ok['F1'] else 'FAIL'}")
    hit = sum(under_covered(zf, M, lp, K, r.integers(0, 2, p), A, np.random.default_rng(i), 2000)[1]["exact"]
              for i in range(20))
    ok["F2"] = hit >= 18
    print(f"F2 search finds the exact best set from {hit} of 20 starts -> {'pass' if ok['F2'] else 'FAIL'}")
    ref = pd.read_csv(ref_csv); ref = ref[(ref.dataset == "diabetes") & (ref.seed == 1)].iloc[0]
    row, rec = run_fw("diabetes", 1, int(ref.K), 3, only=("repair",))
    ok["F3"] = row["repair_kl_before"] == ref.whole_kl_starts
    print(f"F3 sec. 50.83 whole arm reproduced: {row['repair_kl_before']} vs {ref.whole_kl_starts} -> "
          f"{'pass' if ok['F3'] else 'FAIL'}")
    F2, z2, rc = a2_repair(Fz, zf, M, lp, K, A, np.random.default_rng(0))
    after = [float(x) for x in row["repair_kl_starts"].split(";")]; bef = [float(x) for x in row["repair_kl_before"].split(";")]
    ok["F4"] = F2 <= Fz and abs(a2_obj(z2, M, lp, K)[0] - F2) < 1e-12 and all(a <= b for a, b in zip(after, bef))
    print(f"F4 repair never worse: {Fz:.4f} -> {F2:.4f} ({len(rc)} moves tried); {bef} -> {after} -> "
          f"{'pass' if ok['F4'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


# ------------------------------------------------------------------------------------------------ readout
def support_readout(alpha, lw, G, ex):
    """Readout of secs. 50.81-50.85 on inclusion probabilities and weights: live, copies, distinct sets, group distance,
    exact probability of the live sets, weight on sets holding two members of one group, duplicates before merging."""
    pex = np.exp(ex["logprob"]); p = alpha.shape[1]; pw = 2 ** np.arange(p)[::-1]; K = len(lw)
    live, ncopy, dist = copies(alpha, lw, [alpha])
    keep, wt = merge_identical(lw, [alpha])
    S = alpha >= 0.5
    sup = {tuple(S[k].astype(int)) for k, w in zip(keep, wt) if w >= 0.01}
    return dict(live=live, copies=ncopy, distinct=dist,
                tv=float(np.mean([0.5 * np.abs(group_probs(alpha, lw, B) - exact_group(ex, B)).sum() for B in G])),
                mass=float(sum(pex[int(np.array(s) @ pw)] for s in sup)),
                dup=1.0 - len({tuple(S[k]) for k in range(K)}) / K,
                both=float(sum(np.exp(lw[k]) for k in range(K) if any(S[k, B].sum() >= 2 for B in G))),
                comps=";".join(f"{w:.3f}:" + "-".join(map(str, np.flatnonzero(S[k])))
                               for k, w in sorted(zip(keep, wt), key=lambda x: -x[1]) if w >= 0.01))


def merge_identical(lw, params):
    """params: list of (K, p) arrays; components equal in all within 0.01 are merged (weights summed, heavier kept)."""
    w = np.exp(lw); K = len(w)
    order = np.argsort(-w, kind="stable"); keep, wt = [], []
    for k in order:
        for i, l in enumerate(keep):
            if all(np.max(np.abs(P[k] - P[l])) < 0.01 for P in params):
                wt[i] += w[k]; break
        else:
            keep.append(k); wt.append(w[k])
    return np.array(keep), np.array(wt)


def copies(alpha, lw, params):
    keep, wt = merge_identical(lw, params)
    live = [(k, w) for k, w in zip(keep, wt) if w >= 0.01]
    live.sort(key=lambda x: -x[1])
    seen, ncopy = set(), 0
    for k, _ in live:
        s = tuple(np.flatnonzero(alpha[k] >= 0.5))
        if s in seen:
            ncopy += 1
        seen.add(s)
    return len(live), ncopy, len(seen)


def group_probs(alpha, lw, B):
    from itertools import product
    pats = np.array(list(product([0, 1], repeat=len(B))))
    a = np.clip(alpha[:, B], 0, 1)
    pr = np.prod(np.where(pats[None] == 1, a[:, None, :], 1 - a[:, None, :]), axis=2)
    return np.exp(lw) @ pr


def exact_group(ex, B):
    sub = ex["masks"][:, B]
    code = sub @ (2 ** np.arange(len(B))[::-1])
    out = np.zeros(2 ** len(B)); np.add.at(out, code, np.exp(ex["logprob"]))
    return out


def kl_gamma(alpha, lw, M, lp):
    a = np.clip(alpha, 1e-300, 1); b = np.clip(1 - alpha, 1e-300, 1)
    lq = logsumexp(M @ np.log(a).T + (1 - M) @ np.log(b).T + lw, axis=1)
    return float(np.exp(lq) @ (lq - lp))


# ------------------------------------------------------------------------------------------------ checks
def checks():
    ok = {}
    Xs, y, sigma, G, cols, _ = design("diabetes", 1)
    Xs, G = Xs[:, :9], G[:3]                                             # p 9 for speed
    ex = em.exact_posterior(Xs, y, sigma, TAU, 5 / 15)
    M = ex["masks"].astype(float); lp = ex["logprob"]; K = 4
    rng = np.random.default_rng(0)
    z = np.concatenate([rng.normal(0, 1.5, K * M.shape[1]), rng.normal(0, 1, K)])
    F, g = a2_obj(z, M, lp, K)
    eps, gn = 1e-6, np.zeros_like(z)
    for i in range(len(z)):
        e = np.zeros_like(z); e[i] = eps
        gn[i] = (a2_obj(z + e, M, lp, K)[0] - a2_obj(z - e, M, lp, K)[0]) / (2 * eps)
    rel = float(np.max(np.abs(g - gn)) / max(np.max(np.abs(gn)), 1e-12))
    ok["C1"] = rel < 1e-5
    print(f"C1 gradient vs finite differences: max relative error {rel:.1e} -> {'pass' if ok['C1'] else 'FAIL'}")
    m = em.ExplicitMixture(Xs, y, K=K, sigma=sigma, tau=TAU, omega=5 / 15, seed=1)
    m.init_screened(sweeps=30); m.meanfield_multistart(0); m.fit(n_iter=100, S=256)
    a = np.clip(m.alpha, 1e-12, 1 - 1e-12)
    zc = np.concatenate([np.log(a / (1 - a)).ravel(), m.lw])
    Fc = a2_obj(zc, M, lp, K)[0]
    qall, _ = m.block_probs(list(range(M.shape[1])))                    # product order = masks order
    qall = np.clip(qall, 1e-300, None)
    Fi = float(qall @ (np.log(qall) - lp))
    ok["C2"] = abs(Fc - Fi) < 1e-9
    print(f"C2 A2 objective at the current fit {Fc:.12f} vs block_probs KL {Fi:.12f} (|diff| {abs(Fc - Fi):.1e}) -> "
          f"{'pass' if ok['C2'] else 'FAIL'}")
    from scipy.stats import multivariate_normal as mvn
    n = len(y); diffs = []
    lm = lp + ex["logZ"]
    idxs = [0, 5, 77, 200, 311, len(M) - 1]
    ref = None
    for i in idxs:
        S = np.flatnonzero(M[i])
        C = sigma ** 2 * np.eye(n) + TAU ** 2 * Xs[:, S] @ Xs[:, S].T
        s = len(S)
        val = mvn(np.zeros(n), C).logpdf(y) + s * np.log(5 / 15) + (M.shape[1] - s) * np.log1p(-5 / 15)
        if ref is None:
            ref = (val, lm[i])
        else:
            diffs.append(abs((val - ref[0]) - (lm[i] - ref[1])))
    ok["C3"] = max(diffs) < 1e-8
    print(f"C3 enumerated log evidence differences vs Gaussian density: max |diff| {max(diffs):.1e} -> "
          f"{'pass' if ok['C3'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


# ------------------------------------------------------------------------------------------------ main
def run_one(dataset, seed, K, gsize=3, n_starts=20):
    Xs, y, sigma, G, cols, rmax = design(dataset, seed, gsize)
    p = Xs.shape[1]; om = 5 / p                                         # 5 / 15 in secs. 50.74-78
    t0 = time.perf_counter()
    ex = em.exact_posterior(Xs, y, sigma, TAU, om)
    t_ex = time.perf_counter() - t0
    M = ex["masks"].astype(float); lp = ex["logprob"]
    pr = np.sort(np.exp(lp))[::-1]
    n90 = int(np.searchsorted(np.cumsum(pr), 0.9) + 1)
    t0 = time.perf_counter()
    m = em.ExplicitMixture(Xs, y, K=K, sigma=sigma, tau=TAU, omega=om, seed=seed)
    m.init_screened(sweeps=30); m.meanfield_multistart(0); m.fit(n_iter=300, S=256)
    t_cur = time.perf_counter() - t0
    L, se = m.objective(S=16384)
    c_live, c_copy, c_dist = copies(m.alpha, m.lw, [m.alpha, m.mu, m.v])
    c_klg = kl_gamma(m.alpha, m.lw, M, lp)
    t0 = time.perf_counter()
    rng = np.random.default_rng((50074, seed, len(dataset)))
    nr, npost = (10, 9) if n_starts == 20 else (n_starts // 2, n_starts - n_starts // 2 - 1)
    F, tag, al, lw2 = a2_fit(M, lp, K, a2_starts(M, lp, K, m.alpha, m.lw, rng, nr, npost))
    kind = dict(a2_fit.kind)
    t_a2 = time.perf_counter() - t0
    a_live, a_copy, a_dist = copies(al, lw2, [al])
    tv = lambda alpha, lw: float(np.mean([0.5 * np.abs(group_probs(alpha, lw, B) - exact_group(ex, B)).sum() for B in G]))
    expip = ex["pip"]
    keep, wt = merge_identical(lw2, [al])
    comps = ";".join(f"{w:.3f}:" + "-".join(map(str, np.flatnonzero(al[k] >= 0.5)))
                     for k, w in sorted(zip(keep, wt), key=lambda x: -x[1]) if w >= 0.01)
    keepc, wtc = merge_identical(m.lw, [m.alpha, m.mu, m.v])
    compsc = ";".join(f"{w:.3f}:" + "-".join(map(str, np.flatnonzero(m.alpha[k] >= 0.5)))
                      for k, w in sorted(zip(keepc, wtc), key=lambda x: -x[1]) if w >= 0.01)
    # sec. 50.76: exact probability of the distinct supports of the live components, against the top-K sets
    pex = np.exp(lp); pw = 2 ** np.arange(p)[::-1]
    def live_mass(alpha, keep_, wt_):
        sup = {tuple((alpha[k] >= 0.5).astype(int)) for k, w in zip(keep_, wt_) if w >= 0.01}
        return float(sum(pex[int(np.array(s) @ pw)] for s in sup))
    return dict(dataset=dataset, seed=seed, K=K, p=p, sigma=sigma, cols="-".join(map(str, cols)),
                exact_n05=int((pex >= 0.05).sum()), topK_mass=float(np.sort(pex)[::-1][:K].sum()),
                cur_mass=live_mass(m.alpha, keepc, wtc), a2_mass=live_mass(al, keep, wt),
                group_rmax=";".join(f"{r:.2f}" for r in rmax),
                planted_pip=";".join(f"{expip[B[0]]:.2f}" for B in G), exact_n90=n90, logZ=ex["logZ"],
                cur_kl=L + ex["logZ"], cur_kl_se=se, cur_kl_gamma=c_klg, cur_live=c_live, cur_copies=c_copy,
                cur_distinct=c_dist, cur_tv=tv(m.alpha, m.lw), cur_comps=compsc,
                a2_kl=F, a2_start=tag, a2_live=a_live, a2_copies=a_copy, a2_distinct=a_dist, a2_tv=tv(al, lw2),
                a2_comps=comps, sec_exact=t_ex, sec_cur=t_cur, sec_a2=t_a2, gsize=gsize, n_starts=n_starts,
                a2_best_random=kind.get("random", np.nan), a2_best_posterior=kind.get("posterior", np.nan),
                a2_best_current=kind.get("current", np.nan))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dataset", choices=["diabetes", "preterm", *PUBLIC])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--K", type=int, default=K_DEF)
    ap.add_argument("--group-size", dest="gsize", type=int, default=3, help="sec. 50.79: 4 -> 20 features")
    ap.add_argument("--n-starts", dest="n_starts", type=int, default=20, help="sec. 50.79: 10 (5 random, 4 posterior, 1 current)")
    ap.add_argument("--starts", action="store_true", help="sec. 50.81: six kinds of start, 5 each")
    ap.add_argument("--starts-check", dest="starts_check", action="store_true", help="sec. 50.81 checks T1-T3")
    ap.add_argument("--adaptive", action="store_true", help="sec. 50.83: rule-based schedule, whole and lik paths")
    ap.add_argument("--fine", action="store_true", help="sec. 50.83: also the 0.01-nats arms (15 features)")
    ap.add_argument("--arms", nargs="+", help="run only these arms (sec. 50.83: whole, lik, whole_fine, lik_fine; "
                    "sec. 50.85, with --fw: t003, t03, build, repair; sec. 50.87: brep; sec. 50.88: early3, early4; sec. 50.91: brepw, early4w)")
    ap.add_argument("--adaptive-check", dest="adaptive_check", metavar="REF_CSV",
                    help="sec. 50.83 checks A1-A3 (REF_CSV: sec. 50.81 A2S_g3_K2_diabetes.csv)")
    ap.add_argument("--fw", action="store_true", help="sec. 50.85: start temperature and search starts")
    ap.add_argument("--which", type=int, nargs="+", help="sec. 50.87, with --fw: run only these starts (0-4)")
    ap.add_argument("--early-check", dest="early_check", action="store_true", help="sec. 50.88 checks S1-S3")
    ap.add_argument("--place-check", dest="place_check", action="store_true", help="sec. 50.91 checks W1-W3")
    ap.add_argument("--fw-check", dest="fw_check", metavar="REF_CSV",
                    help="sec. 50.85 checks F1-F4 (REF_CSV: sec. 50.83 A2A_g3_K2_diabetes.csv)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.check:
        checks(); return
    if a.starts_check:
        starts_checks(); return
    if a.adaptive_check:
        adaptive_checks(a.adaptive_check); return
    if a.early_check:
        early_checks(); return
    if a.place_check:
        place_checks(); return
    if a.fw_check:
        fw_checks(a.fw_check); return
    rows = []
    if a.adaptive or a.fw:
        import json
        trajs = {}
        for s in a.seeds:
            r, tr = (run_fw(a.dataset, s, a.K, a.gsize, only=a.arms, which=a.which) if a.fw else
                     run_adaptive(a.dataset, s, a.K, a.gsize, a.fine, only=a.arms))
            rows.append(r); trajs[str(s)] = tr
            print(f"{a.dataset} seed {s} K {a.K} p {r['p']}: " + " | ".join(
                f"{n} {r[n + '_kl']:.4f} c{r[n + '_copies']}/{r[n + '_live']} "
                + (f"stages {r[n + '_stages']} " if n + "_stages" in r else "") + f"{r[n + '_sec']:.0f}s" for n in tr), flush=True)
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
            with open(a.out[:-4] + ".json", "w") as f:
                json.dump(trajs, f)
        return
    for s in a.seeds:
        if a.starts:
            r = run_starts(a.dataset, s, a.K, a.gsize)
            rows.append(r)
            print(f"{a.dataset} seed {s} K {a.K} p {r['p']}: " + " | ".join(
                f"{n} {r[n + '_kl']:.3f} c{r[n + '_copies']}/{r[n + '_live']} {r[n + '_sec']:.0f}s"
                for n in ("random", "tempered", "indep", "search", "current", "posterior")), flush=True)
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
            continue
        r = run_one(a.dataset, s, a.K, a.gsize, a.n_starts)
        rows.append(r)
        print(f"{a.dataset} seed {s}: current live {r['cur_live']} copies {r['cur_copies']} tv {r['cur_tv']:.3f} "
              f"KL {r['cur_kl']:.3f} (gamma {r['cur_kl_gamma']:.3f}) | A2 live {r['a2_live']} copies {r['a2_copies']} "
              f"tv {r['a2_tv']:.3f} KL {r['a2_kl']:.3f} [{r['a2_start']}] | n90 {r['exact_n90']} | "
              f"{r['sec_cur']:.0f}s / {r['sec_a2']:.0f}s", flush=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
