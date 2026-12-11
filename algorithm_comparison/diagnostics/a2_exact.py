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
def design(dataset, seed, gsize=3):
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


# ------------------------------------------------------------------------------------------------ readout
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
    ap.add_argument("--dataset", choices=["diabetes", "preterm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--K", type=int, default=K_DEF)
    ap.add_argument("--group-size", dest="gsize", type=int, default=3, help="sec. 50.79: 4 -> 20 features")
    ap.add_argument("--n-starts", dest="n_starts", type=int, default=20, help="sec. 50.79: 10 (5 random, 4 posterior, 1 current)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.check:
        checks(); return
    rows = []
    for s in a.seeds:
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
