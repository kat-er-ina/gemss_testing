"""Plan sec. 50.122: the sampled remainder with fresh draws at every step (user, 2026-12-22: "yes", then "go").

Fit       each fit of a2_listed's build-up = a2_listed.fit_L at the cap (as now), then an Adam phase on the full objective
            F(z) = sum_gamma q(gamma) (log q(gamma) - lp(gamma)),   lp = score - log Z^ (log Z^ fixed in the phase),
          with Liu et al.'s (ICML 2019, Eq. 8 and 19) Rao-Blackwellized gradient: the list L summed exactly, the rest
          estimated from M fresh draws v_m ~ q | off L (draw from q, reject listed sets) at every iteration,
            g^ = sum_{L} q g(gamma) + q(off L) (1/M) sum_m g(v_m),   g(gamma) = (f(gamma) + 1 - b) grad log q(gamma),
          f = log q - lp, b = Mai et al.'s per-coordinate baseline Cov(s h, s) / V(s) (h = f + 1, s = score function)
          estimated on the previous iteration's draws (so it is fixed given the current ones; Mai et al. 2026, S1.2).
          Unbiased for the exact gradient for any list chosen without the current draws (Liu et al.'s Eq. 5-7).
          The list is relisted at the cap every RELIST iterations from the current fit. Optimiser (Mai et al., S1.3): Adam
          with M = 300; stop when the objective's estimate has not improved by 1e-4 over 200 iterations or after 3,000;
          keep the iterate with the best estimate. The gain search and placement get the listed KL (as sec. 50.120).
Start     chosen by Liu et al.'s estimate of E_q[log q - score] (no log Z^, so starts compare on one footing) with
          2,000 draws off the list.
Readouts  both on the same chosen fit: sec. 50.114's readout on the capped list, and sec. 50.120's stratified readout.
Rate      calibrated on fresh seeds 21-22 by Mai et al.'s criterion (S1.3): the fits' estimates with 2,000 draws; rates
          within two combined Monte Carlo standard errors of the best count as equal; then the smallest standard error.
Usage     (AMVI_RESULTS = the results/amvi folder holding the stored fits)
          a2_rb.py --check                                  (R0-R3)
          a2_rb.py --calibrate --out ../results/amvi/a2_rb/calib.csv [--procs 8]
          a2_rb.py --calib-analyze ../results/amvi/a2_rb/calib.csv
          a2_rb.py --r4 LR                                  (R4 at the chosen rate)
          a2_rb.py --lr LR --out ../results/amvi/a2_rb/rb.csv [--procs 8] [--only diabetes:11:3]
          a2_rb.py --analyze ../results/amvi/a2_rb/rb.csv
"""
import argparse, csv, os, sys, time
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2_exact as ax                                       # noqa: E402
import a2_listed as al                                      # noqa: E402
import a2_factorial as af                                   # noqa: E402
import a2_disjoint as dj                                    # noqa: E402  (prep, a2_ref, RES)
import a2_hypotheses as hy                                  # noqa: E402
import a2_sampled as sa                                     # noqa: E402  (parts, draw, build, readout_S, best_known)

TARGET = al.TARGET
CAPS = (50, 200)
M_DRAW, M_EVAL, N_READ = 300, 2000, 1000
MAX_IT, PATIENCE, MIN_IMP, RELIST = 3000, 200, 1e-4, 100
LR_GRID = (0.01, 0.05, 0.10, 0.20, 0.30)
MAX_TOTAL, MAX_TOTAL_EVAL = 20_000, 200_000                 # draws from q at most per iteration / per evaluation
                                                             # (rejection; fewer than M accepted keeps it unbiased)
QC_MIN = 1e-10                                               # q's mass off the list below this: no remainder term
N_EACH = sa.N_EACH
SAMPLED_CSV = os.path.join(dj.RES, "a2_sampled", "sampled.csv")


# ------------------------------------------------------------------------------------------------ scores and draws
_HASH_W = {}


def setcodes(G):
    """One integer per set: the bit code (bit j = feature j) up to 62 features, as a2_hypotheses; beyond that a 64-bit
    hash (random odd weights, arithmetic mod 2^64; sec. 50.124: the bit code overflows at p 220 / 487). Collisions have
    probability ~ n^2 / 2^64, negligible for the millions of sets of one fit."""
    p = G.shape[1]
    if p <= 62:
        return hy.codes_of(G)
    W = _HASH_W.get(p)
    if W is None:
        W = _HASH_W[p] = np.random.default_rng(50124).integers(1, 2 ** 63, p, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    with np.errstate(over="ignore"):
        return (np.asarray(G, np.uint64) * W[None, :]).sum(1, dtype=np.uint64).view(np.int64)


class Scorer:
    """Scores of sets by integer code, through T.score (so T's cache and log Z^ see every scored set)."""
    def __init__(self, T):
        self.T, self.c = T, {}

    def lp(self, G):
        codes = setcodes(G)
        u, first, inv = np.unique(codes, return_index=True, return_inverse=True)
        vals = np.empty(len(u))
        for i, (c, r) in enumerate(zip(u.tolist(), first.tolist())):
            v = self.c.get(c)
            if v is None:
                v = self.T.score(G[r]); self.c[c] = v
            vals[i] = v
        return vals[inv]


def draw_off(z, K, p, M, Lcodes, qC, rng, max_total=MAX_TOTAL):
    """M draws from q restricted to the sets off the list (rejection); fewer if max_total draws from q do not give M."""
    out, n_acc, total = [], 0, 0
    batch = int(min(max(1.5 * M / max(qC, 1e-12), M), 20_000))
    while n_acc < M and total < max_total:
        n = min(batch, max_total - total)
        G = sa.draw(z, K, p, n, rng); total += n
        off = ~np.isin(setcodes(G), Lcodes)
        out.append(G[off]); n_acc += int(off.sum())
    G = np.concatenate(out)[:M] if out else np.zeros((0, p), np.uint8)
    return G, total


# ------------------------------------------------------------------------------------------------ estimator
def terms(z, K, G, lp, w, b):
    """sum_n w_n (h_n - b) s(gamma_n) over rows G (h = f + 1, f = log q - lp, s = grad log q) and sum_n w_n f_n.
    w = None: w = q (the listed part). Returns the value part, the gradient part, f, log q, responsibilities."""
    p = G.shape[1]
    la, l1a, lpi = sa.parts(z, K, p)
    A = G @ la.T + (1 - G) @ l1a.T + lpi
    lq = logsumexp(A, axis=1); R = np.exp(A - lq[:, None]); f = lq - lp
    if w is None:
        w = np.exp(lq)
    h = f + 1.0; alpha = np.exp(la); pi = np.exp(lpi)
    U = R * (w * h)[:, None]; V = R * w[:, None]
    bth = b[:K * p].reshape(K, p); bph = b[K * p:]
    gth = (U.T @ G - alpha * U.sum(0)[:, None]) - bth * (V.T @ G - alpha * V.sum(0)[:, None])
    gph = (U.sum(0) - pi * float((w * h).sum())) - bph * (V.sum(0) - pi * float(w.sum()))
    return float(w @ f), np.concatenate([gth.ravel(), gph]), f, lq, R


def baseline(z, K, G, f, R):
    """Mai et al.'s variance-minimising per-coordinate baseline Cov(s h, s) / V(s) on one batch of draws."""
    p = G.shape[1]
    la, _, lpi = sa.parts(z, K, p)
    s = np.concatenate([(R[:, :, None] * (G[:, None, :] - np.exp(la)[None])).reshape(len(G), K * p),
                        R - np.exp(lpi)[None]], axis=1)
    h = (f + 1.0)[:, None]
    sc = s - s.mean(0); var = (sc ** 2).mean(0)
    cov = ((s * h - (s * h).mean(0)) * sc).mean(0)
    return np.where(var > 1e-14, cov / np.maximum(var, 1e-300), 0.0)


def estimate(z, K, ML, lpL, Lcodes, lp_of, b, M, rng):
    """Liu et al.'s estimate of F and of its gradient at z. Returns F^, g^, qC, the draws' (G, f, R) for the baseline."""
    p = ML.shape[1]
    FL, gL, _, lqL, _ = terms(z, K, ML, lpL, None, b)
    qC = max(0.0, 1.0 - float(np.exp(lqL).sum()))
    if qC < QC_MIN:
        return FL, gL, qC, None, 0
    Gd, tot = draw_off(z, K, p, M, Lcodes, qC, rng)
    if not len(Gd):
        return FL, gL, qC, None, tot
    Gf = Gd.astype(float)
    FD, gD, fD, _, RD = terms(z, K, Gf, lp_of(Gd), np.full(len(Gd), qC / len(Gd)), b)
    return FL + FD, gL + gD, qC, (Gf, fD, RD), tot


def listing(z, K, p, cap, lp_of):
    """The list at the cap: keys, coverage, rows (float), lp of the rows, sorted codes. lp_of must already hold the shift
    (score - log Z^): the listed part and the draws use the same function (2026-12-22 fix: the draws had missed it)."""
    keys, cov = al.list_mixture(z, K, p, TARGET, cap)
    ML = np.array(list(keys.values()), np.uint8)
    return keys, cov, ML.astype(float), lp_of(ML), np.sort(setcodes(ML))


def adam_phase(z, K, p, cap, lr, rng, lp_of, lz, M=M_DRAW, max_it=MAX_IT):
    """Adam on F with Liu et al.'s estimator; the list relisted every RELIST iterations; Mai et al.'s stopping rule;
    returns the iterate with the best estimate."""
    lo = np.r_[np.full(K * p, -25.0), np.full(K, -40.0)]; hi = -lo
    m = np.zeros_like(z); v = np.zeros_like(z); b = np.zeros_like(z)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best_F, best_z, imp_F, imp_t = np.inf, z.copy(), np.inf, 0
    F_first, n_draw = None, 0
    lp_sh = lambda G: lp_of(G) - lz                                   # one shift for the list and the draws
    for t in range(1, max_it + 1):
        if (t - 1) % RELIST == 0:
            _, _, ML, lpL, Lc = listing(z, K, p, cap, lp_sh)
        F, g, qC, batch, tot = estimate(z, K, ML, lpL, Lc, lp_sh, b, M, rng)
        n_draw += tot
        F_first = F if F_first is None else F_first
        if F < best_F:
            best_F, best_z = F, z.copy()
        if F < imp_F - MIN_IMP:
            imp_F, imp_t = F, t
        elif t - imp_t >= PATIENCE:
            break
        if batch is not None and len(batch[0]) > 1:
            b = baseline(z, K, *batch)
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        z = np.clip(z - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps), lo, hi)
    return best_z, dict(iters=t, F_first=F_first, F_best=best_F, n_draw=n_draw)


class RBFit:
    """a2_listed.fit_L at the cap, then the Adam phase. Returns the listed KL (what the gain search expects)."""
    def __init__(self, cap, lr, rng, exact=None):
        self.cap, self.lr, self.rng, self.exact, self.keys = cap, lr, rng, exact, None
        self.last = {}

    def __call__(self, z, K, T):
        F0, z, info = al.fit_L(z, K, T, TARGET, self.cap)
        kl_before = self.exact_kl(z, K)
        sc = getattr(T, "sc", None) or Scorer(T); T.sc = sc
        lz = T.logZ()
        z, ainfo = adam_phase(z, K, T.p, self.cap, self.lr, self.rng, sc.lp, lz)
        keys, cov = al.list_mixture(z, K, T.p, TARGET, self.cap)
        for g in keys.values():
            T.score(g)
        lz2 = T.logZ(); M, lpL = al.rows(keys, T, lz2)
        F = float(al.a2_obj_L(z, M, lpL, K)[0])
        left = 1.0 - float(np.exp(ax.log_q(z, M, K)).sum())
        self.keys = keys
        self.last = dict(kl_before=kl_before, kl_after=self.exact_kl(z, K))
        return F, z, dict(rounds=info["rounds"], n_list=len(M), cov=cov, left=left, lz=lz2, grew=info["grew"],
                          iters=ainfo["iters"], n_draw=ainfo["n_draw"], **self.last)

    def exact_kl(self, z, K):
        if self.exact is None:
            return np.nan
        M, lpx = self.exact
        lq = ax.log_q(z, M, K)
        return float(np.exp(lq) @ (lq - lpx))


def F_eval(z, K, T, cap, rng, M=M_EVAL):
    """Liu et al.'s estimate of E_q[log q - score] (no log Z^) with M draws off the list, and its standard error."""
    sc = getattr(T, "sc", None) or Scorer(T); T.sc = sc
    _, _, ML, lpL, Lc = listing(z, K, T.p, cap, sc.lp)
    FL, _, _, lqL, _ = terms(z, K, ML, lpL, None, np.zeros(len(z)))
    qC = max(0.0, 1.0 - float(np.exp(lqL).sum()))
    if qC < QC_MIN:
        return FL, 0.0
    Gd, _ = draw_off(z, K, T.p, M, Lc, qC, rng, MAX_TOTAL_EVAL)
    if not len(Gd):
        return FL, 0.0
    _, _, fD, _, _ = terms(z, K, Gd.astype(float), sc.lp(Gd), np.full(len(Gd), qC / len(Gd)), np.zeros(len(z)))
    return FL + qC * float(fD.mean()), qC * float(fD.std() / np.sqrt(len(fD)))


# ------------------------------------------------------------------------------------------------ runs
def setup(ds, seed, gsize):
    prob = dj.prep(ds, seed, gsize); p = prob["p"]; ex = prob["ex"]
    A = np.abs(np.nan_to_num(np.corrcoef(prob["Xs"], rowvar=False))); np.fill_diagonal(A, 0.0)
    return prob, p, ex, ex["masks"].astype(float), ex["logprob"], A


def starts(ds, seed, gsize, K, p):
    rng0 = np.random.default_rng((50081, seed, len(ds), gsize))
    rand = [np.concatenate([rng0.normal(0, 2, K * p), np.zeros(K)]) for _ in range(N_EACH)]
    return rand, (lambda i: np.random.default_rng((50101, seed, len(ds), gsize, K, i)))


def fit_starts(prob, M, lpx, A, ds, seed, gsize, K, cap, lr):
    """The five starts of the rb build-up; per start the fit, its exact KL, its estimate with M_EVAL draws."""
    p = prob["p"]; rand, srng = starts(ds, seed, gsize, K, p)
    T = af.FTarget(prob["model"]); res = []
    for i in range(N_EACH):
        fitter = RBFit(cap, lr, np.random.default_rng((50122, seed, len(ds), gsize, K, i, cap)), exact=(M, lpx))
        t1 = time.perf_counter()
        F, z, rec = sa.build(rand[i], K, T, A, srng(i), cap, fitter)
        sec = time.perf_counter() - t1
        lq = ax.log_q(z, M, K)
        Fe, se = F_eval(z, K, T, cap, np.random.default_rng((50122, seed, len(ds), gsize, K, i, cap, 1)))
        res.append(dict(z=z, rec=rec, kl=float(np.exp(lq) @ (lq - lpx)), sec=sec, Fe=Fe, se=se, keys=fitter.keys,
                        kl_before=rec[-1]["kl_before"], kl_after=rec[-1]["kl_after"]))
    return T, res


def calib_problem(job):
    ds, seed, gsize = job
    prob, p, ex, M, lpx, A = setup(ds, seed, gsize)
    rows = []
    for K in (2, 3, 4):
        for cap in CAPS:
            for lr in LR_GRID:
                _, res = fit_starts(prob, M, lpx, A, ds, seed, gsize, K, cap, lr)
                for i, r in enumerate(res):
                    rows.append(dict(dataset=ds, seed=seed, p=p, K=K, cap=cap, lr=lr, start=i, kl=r["kl"], Fe=r["Fe"],
                                     se=r["se"], sec=r["sec"], iters=int(np.median([s["iters"] for s in r["rec"]])),
                                     kl_before=r["kl_before"], kl_after=r["kl_after"]))
                print(f"calib {ds} {seed} p {p} K {K} cap {cap} lr {lr}: KL {';'.join('%.4f' % r['kl'] for r in res)} | "
                      f"{sum(r['sec'] for r in res):.0f}s", flush=True)
    return rows


def calib_analyze(path):
    """Mai et al.'s criterion per fit (problem, K, cap, start): the rates within two combined standard errors of the
    lowest estimate count as equal; among them the smallest standard error wins. The most frequent winner is chosen."""
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("kl", "Fe", "se", "sec", "lr", "kl_before", "kl_after"):
            r[k] = float(r[k])
    fits = {}
    for r in rows:
        fits.setdefault((r["dataset"], r["seed"], r["p"], r["K"], r["cap"], r["start"]), []).append(r)
    wins = {lr: 0 for lr in LR_GRID}; wins_cap = {}
    for key, R in fits.items():
        best = min(R, key=lambda r: r["Fe"])
        eq = [r for r in R if r["Fe"] - best["Fe"] <= 2 * np.hypot(r["se"], best["se"])]
        w = min(eq, key=lambda r: (r["se"], r["lr"]))["lr"]
        wins[w] += 1; wins_cap.setdefault(key[4], {lr: 0 for lr in LR_GRID})[w] += 1
    print(f"{len(fits)} fits; winners by Mai et al.'s criterion: {wins}")
    for cap, W in sorted(wins_cap.items()):
        print(f"  cap {cap}: {W}")
    # information only: exact KL by rate (median over fits of KL minus the fit's best KL over rates), time
    for lr in LR_GRID:
        d = [r["kl"] - min(x["kl"] for x in R) for R in fits.values() for r in R if r["lr"] == lr]
        imp = [r["kl_before"] - r["kl_after"] for r in rows if r["lr"] == lr]
        print(f"  lr {lr}: exact KL above the best rate: median {np.median(d):.4f}, within 0.02 {np.mean(np.array(d) <= 0.02):.2f}; "
              f"Adam phase (last step) lowers the exact KL by median {np.median(imp):.4f}, worsens in {np.mean(np.array(imp) < -1e-4):.2f}; "
              f"sec per build-up median {np.median([r['sec'] for r in rows if r['lr'] == lr]):.1f}")
    chosen = max(LR_GRID, key=lambda lr: (wins[lr], -lr))
    print(f"CHOSEN learning rate {chosen}")


def run_problem(job, lr):
    ds, seed, gsize = job
    t0 = time.perf_counter()
    prob, p, ex, M, lpx, A = setup(ds, seed, gsize)
    lpc = hy.by_code(ex); ex_h, _ = hy.exact_hyp(lpc)
    rows = []
    for K in (2, 3, 4):
        for cap in CAPS:
            T, res = fit_starts(prob, M, lpx, A, ds, seed, gsize, K, cap, lr)
            pick = int(np.argmin([r["Fe"] for r in res])); z = res[pick]["z"]
            keys, _ = al.list_mixture(z, K, p, TARGET, cap); L = np.array(list(keys.values()))
            ro_l, _, _, nt = hy.readout(lpc, hy.codes_of(L), p)
            ro_s, nt_s, n_off = sa.readout_S(lpc, z, K, p, L, np.random.default_rng((50122, seed, len(ds), gsize, K, cap, 2)),
                                             N_READ)
            err_l, miss_l = hy.fit_error(ex_h, ro_l); err_s, miss_s = hy.fit_error(ex_h, ro_s)
            steps = [s for r in res for s in r["rec"]]
            fmt_all = lambda ro: ";".join(f"{v:.5f}:{hy.fmt(m, p)}" for m, v in sorted(ro.items(), key=lambda x: -x[1]) if v >= hy.KEEP)
            rows.append(dict(
                family=f"planted{p}", dataset=ds, seed=seed, p=p, K=K, cap=cap, arm="rb", lr=lr,
                kl=res[pick]["kl"], kl_starts=";".join(f"{r['kl']:.4f}" for r in res), pick=pick,
                kl_before=res[pick]["kl_before"], kl_after=res[pick]["kl_after"],
                kl_before_starts=";".join(f"{r['kl_before']:.4f}" for r in res),
                kl_after_starts=";".join(f"{r['kl_after']:.4f}" for r in res),
                left=sa.stored_left(z, K, p, cap), left_max=max(s["left"] for s in steps),
                err_l=err_l, ok_l=int(err_l <= hy.TOL), n_missed_l=len(miss_l), missed_mass_l=sum(ex_h[m] for m in miss_l),
                err_s=err_s, ok_s=int(err_s <= hy.TOL), n_missed_s=len(miss_s), missed_mass_s=sum(ex_h[m] for m in miss_s),
                ex_n_major=sum(v >= hy.MAJOR for v in ex_h.values()),
                ro_all_l=fmt_all(ro_l), ro_all_s=fmt_all(ro_s), ex_all=fmt_all(ex_h),
                readout_off=n_off, touched=nt, n_scored=len(T.cache),
                iters_med=float(np.median([s["iters"] for s in steps])), iters_max=max(s["iters"] for s in steps),
                sec=sum(r["sec"] for r in res)))
            r = rows[-1]
            print(f"{ds} {seed} p {p} K {K} cap {cap} rb: KL {r['kl']:.4f} (listed start {r['kl_before']:.4f}) | off-list "
                  f"{r['left']:.3f} | readout err listed {err_l:.3f} strat {err_s:.3f} | iters {r['iters_med']:.0f} | "
                  f"{r['sec']:.0f}s", flush=True)
    print(f"{ds} {seed} g{gsize} done in {time.perf_counter() - t0:.0f}s", flush=True)
    return rows


# ------------------------------------------------------------------------------------------------ analysis
def krule(R, col_ro, col_ok):
    probs = {}
    for r in R:
        probs.setdefault((r["dataset"], r["seed"], r["p"]), {})[r["K"]] = r
    st, acc, big = 0, 0, 0
    for Q in probs.values():
        ro = {K: hy.parse_all(Q[K][col_ro]) for K in Q}; ex = hy.parse_all(Q[2]["ex_all"])
        k = 2 if hy.change(ro[2], ro[3]) <= hy.TOL else 3 if hy.change(ro[3], ro[4]) <= hy.TOL else None
        if k:
            st += 1; acc += int(Q[k][col_ok])
            big += any(v >= hy.BIG and h not in ro[k] for h, v in ex.items())
    return st, acc, big, len(probs), (st > 0 and acc >= 0.9 * st and big == 0)


def analyze(path):
    rb = list(csv.DictReader(open(path)))
    old = list(csv.DictReader(open(SAMPLED_CSV)))
    for r in rb + old:
        for k in ("seed", "p", "K", "cap"):
            r[k] = int(float(r[k]))
        r["kl"] = float(r["kl"])
    ref = {}
    for r in rb + old:
        key = (r["dataset"], r["seed"], r["p"], r["K"])
        if key not in ref:
            ref[key] = sa.best_known(r["dataset"], r["seed"], r["p"] // 5, r["K"])
        ref[key] = min(ref[key], r["kl"])                                 # best known includes every fit of both tests
    gap = lambda r: r["kl"] - ref[(r["dataset"], r["seed"], r["p"], r["K"])]
    for r in rb:
        for k in ("left", "err_l", "err_s", "kl_before", "kl_after", "sec", "iters_med", "n_missed_l", "n_missed_s"):
            r[k] = float(r[k])
    for r in old:
        r["left"] = float(r["left"]); r["sec"] = float(r["sec"])
    verdict = {}
    for cap in sorted({r["cap"] for r in rb}):
        L = [r for r in old if r["cap"] == cap and r["arm"] == "listed"]
        R = [r for r in rb if r["cap"] == cap]
        r1 = {}
        for size in (15, 20):
            for name, S in (("listed", [r for r in L if r["p"] == size]), ("rb", [r for r in R if r["p"] == size])):
                hits = sum(gap(r) <= 0.02 for r in S)
                byK = {K: sum(gap(r) <= 0.02 for r in S if r["K"] == K) for K in (2, 3, 4)}
                extra = ""
                if name == "rb":
                    r1[size] = (hits, len(S))
                    extra = (f"; readout within 0.02: listed {sum(r['err_l'] <= hy.TOL for r in S)}, stratified "
                             f"{sum(r['err_s'] <= hy.TOL for r in S)}; missed {int(sum(r['n_missed_l'] for r in S))} / "
                             f"{int(sum(r['n_missed_s'] for r in S))}; iters median {np.median([r['iters_med'] for r in S]):.0f}")
                print(f"cap {cap} {name:6s} {size} features: within 0.02 of best known {hits} of {len(S)} (K {byK}); off-list median "
                      f"{np.median([r['left'] for r in S]):.3f}; sec median {np.median([r['sec'] for r in S]):.0f}{extra}")
        # the Adam phase against its own listed start (last build-up step of the chosen start)
        miss = [r for r in R if r["kl_before"] - ref[(r["dataset"], r["seed"], r["p"], r["K"])] > 0.02]
        print(f"cap {cap} rb vs its listed start: lower in {sum(r['kl_after'] < r['kl_before'] - 1e-4 for r in R)} of {len(R)}, "
              f"higher in {sum(r['kl_after'] > r['kl_before'] + 1e-4 for r in R)}; median change "
              f"{np.median([r['kl_after'] - r['kl_before'] for r in R]):+.4f}; where the start misses by > 0.02: lower in "
              f"{sum(r['kl_after'] < r['kl_before'] - 1e-4 for r in miss)} of {len(miss)}")
        res = {}
        for name, S, col_ro, col_ok in (("listed", L, "ro_all", "ok"), ("rb/listed readout", R, "ro_all_l", "ok_l"),
                                        ("rb/stratified readout", R, "ro_all_s", "ok_s")):
            st, acc, big, n, ok = krule(S, col_ro, col_ok)
            res[name] = ok
            print(f"cap {cap} {name:22s} K rule: {st} of {n} stop; {acc} of {st} within 0.02; stops missing a hypothesis >= "
                  f"{hy.BIG}: {big} -> {'meets' if ok else 'fails'}")
        p1 = all(h >= 54 and n == 60 for h, n in r1.values())
        p2 = res["rb/listed readout"] or res["rb/stratified readout"]
        verdict[cap] = "PASS" if p1 and p2 else "FAIL"
        print(f"==== cap {cap}: rb rule 1 {'pass' if p1 else 'fail'}, rule 2 {'meets' if p2 else 'fails'} "
              f"(listed readout {'meets' if res['rb/listed readout'] else 'fails'}, stratified "
              f"{'meets' if res['rb/stratified readout'] else 'fails'}) -> {verdict[cap]}\n")
    print("VERDICT", verdict)


# ------------------------------------------------------------------------------------------------ checks
def checks():
    ok = {}
    # R0: the listed arm rerun on diabetes 11 (15 features) reproduces sec. 50.121's stored rows
    prob, p, ex, M, lpx, A = setup("diabetes", 11, 3)
    stored = {(int(r["K"]), int(r["cap"])): r["kl_starts"] for r in csv.DictReader(open(SAMPLED_CSV))
              if r["arm"] == "listed" and r["dataset"] == "diabetes" and int(r["seed"]) == 11 and int(r["p"]) == 15}
    same = True
    for K in (2, 3, 4):
        rand, srng = starts("diabetes", 11, 3, K, p)
        for cap in CAPS:
            T = af.FTarget(prob["model"]); kls = []
            for i in range(N_EACH):
                _, z, _ = sa.build(rand[i], K, T, A, srng(i), cap, sa.ListedFit(cap))
                lq = ax.log_q(z, M, K); kls.append(float(np.exp(lq) @ (lq - lpx)))
            got = ";".join(f"{x:.4f}" for x in kls)
            same &= got == stored[(K, cap)]
            print(f"R0 K {K} cap {cap}: {got} vs stored {stored[(K, cap)]}")
    ok["R0"] = same
    # R1: every set in the summed part -> the estimate is the exact KL and a2_obj's gradient, whatever the baseline
    lpc = hy.by_code(ex); lp_of = lambda G: lpc[hy.codes_of(G)]
    K = 3; rng = np.random.default_rng(3)
    z = np.concatenate([rng.normal(0, 2, K * p), np.array([0.3, -0.2, 0.1])])
    Fa, ga = ax.a2_obj(z, M, lpx, K)
    F, g, qC, _, _ = estimate(z, K, M, lpx, np.sort(hy.codes_of(ex["masks"])), lp_of, rng.normal(0, 3, len(z)), M_DRAW, rng)
    ok["R1"] = abs(F - Fa) < 1e-9 and np.max(np.abs(g - ga)) < 1e-7 and qC < QC_MIN
    print(f"R1 every set summed: F {F:.10f} vs exact {Fa:.10f}; max gradient diff {np.max(np.abs(g - ga)):.1e}; q off {qC:.1e} "
          f"-> {'pass' if ok['R1'] else 'FAIL'}")
    # R2 / R3: at a stored fit (perturbed, so the gradient is not ~0) relisted at cap 50: unbiased, and the baseline
    _, zs = dj.a2_ref("diabetes", 11, 3, 3); ref, _ = dj.a2_ref("diabetes", 11, 3, 3)
    z = zs[int(ref["lbuild_pick"])] + np.random.default_rng(5).normal(0, 0.3, K * p + K)
    _, ga = ax.a2_obj(z, M, lpx, K)
    # the production path: the build-up's scorer and a log Z^ from a partial cache (so the shift is not the true log Z)
    Tq = af.FTarget(prob["model"]); scq = Scorer(Tq)
    for zz in zs:
        for g in al.list_mixture(zz, K, p, TARGET, 50)[0].values():
            Tq.score(g)
    lz = Tq.logZ(); lp_of = lambda G: scq.lp(G) - lz
    print(f"R2 shift: log Z^ from {len(Tq.cache)} cached sets; true log Z minus log Z^ = "
          f"{float(scq.lp(ex['masks'][:1])[0] - lpx[0]) - lz:.4f}")
    _, _, ML, lpL, Lc = listing(z, K, p, 50, lp_of)
    rng = np.random.default_rng(6)
    _, _, qC, batch, _ = estimate(z, K, ML, lpL, Lc, lp_of, np.zeros(len(z)), M_DRAW, rng)
    b = baseline(z, K, *batch)
    n_rep = 20_000; est = {"b": [], "0": []}
    for _ in range(n_rep):
        est["b"].append(estimate(z, K, ML, lpL, Lc, lp_of, b, M_DRAW, rng)[1])
        est["0"].append(estimate(z, K, ML, lpL, Lc, lp_of, np.zeros(len(z)), M_DRAW, rng)[1])
    E = np.array(est["b"]); mean, se = E.mean(0), E.std(0) / np.sqrt(n_rep)
    # coordinates the draws resolve (SE >= 1e-12) are tested against 4 SE; the others (logits saturated at inclusion ~1 or
    # ~0, whose gradient comes from sets of probability ~1e-9 that n_rep * M draws never see, so their SE is ~0 and
    # meaningless) only against an absolute floor of 1e-6 (2026-12-22, after the first run failed on exactly these)
    d = np.abs(mean - ga); res_ = se >= 1e-12
    zsc = d / np.maximum(se, 1e-300)
    ok["R2"] = bool(np.all(zsc[res_] < 4) and np.all(d[~res_] < 1e-6))
    print(f"R2 q off the list {qC:.3f}, {n_rep} estimates with the baseline: {res_.sum()} resolved coordinates, largest "
          f"|mean - exact| / SE {zsc[res_].max():.2f}; {(~res_).sum()} unresolved (SE < 1e-12), largest |mean - exact| "
          f"{d[~res_].max() if (~res_).any() else 0:.1e}; |exact gradient| {np.linalg.norm(ga):.3f}, |mean - exact| "
          f"{np.linalg.norm(mean - ga):.1e} -> {'pass' if ok['R2'] else 'FAIL'}")
    E0 = np.array(est["0"]); se0 = E0.std(0) / np.sqrt(n_rep)
    z0 = np.abs(E0.mean(0) - ga)[se0 >= 1e-12] / se0[se0 >= 1e-12]
    ratio = float(E.var(0).sum() / E0.var(0).sum())
    ok["R3"] = ratio <= 1.0
    print(f"R3 total variance with / without the baseline: {ratio:.3f} (without: largest |mean - exact| / SE over resolved "
          f"coordinates {z0.max():.2f}) -> {'pass' if ok['R3'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


R4_PROBLEMS = (("diabetes", 11, 3, 3), ("preterm", 12, 3, 2), ("diabetes", 13, 4, 3), ("preterm", 14, 4, 4))


def check_r4(lr):
    """R4: from the best known fit (sec. 50.110's chosen start), the Adam phase alone ends within 0.005 nats (exact KL)."""
    allok = True
    for ds, seed, gsize, K in R4_PROBLEMS:
        prob, p, ex, M, lpx, A = setup(ds, seed, gsize)
        ref, zs = dj.a2_ref(ds, seed, gsize, K); z0 = zs[int(ref["lbuild_pick"])]
        for cap in CAPS:
            T = af.FTarget(prob["model"]); sc = Scorer(T)
            keys, _ = al.list_mixture(z0, K, p, TARGET, cap)
            for g in keys.values():
                T.score(g)
            t1 = time.perf_counter()
            z1, info = adam_phase(z0.copy(), K, p, cap, lr, np.random.default_rng((50122, 4, seed, cap)), sc.lp, T.logZ())
            kl = lambda z: float(np.exp(ax.log_q(z, M, K)) @ (ax.log_q(z, M, K) - lpx))
            d = kl(z1) - kl(z0); allok &= d <= 0.005
            print(f"R4 {ds} {seed} g{gsize} K {K} cap {cap}: exact KL {kl(z0):.4f} -> {kl(z1):.4f} ({d:+.4f}); iters "
                  f"{info['iters']}; {time.perf_counter() - t1:.1f}s -> {'pass' if d <= 0.005 else 'FAIL'}", flush=True)
    print("R4", "pass" if allok else "FAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--calib-analyze")
    ap.add_argument("--r4", type=float)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--out")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--analyze")
    a = ap.parse_args()
    if a.check:
        checks(); return
    if a.calib_analyze:
        calib_analyze(a.calib_analyze); return
    if a.r4 is not None:
        check_r4(a.r4); return
    if a.analyze:
        analyze(a.analyze); return
    from functools import partial
    from multiprocessing import Pool
    seeds = (21, 22) if a.calibrate else range(11, 21)
    jobs = [(d, s, g) for g in (4, 3) for d in ("diabetes", "preterm") for s in seeds]
    if a.only:
        jobs = [(d, int(s), int(g)) for d, s, g in (x.split(":") for x in a.only)]
    fn = calib_problem if a.calibrate else partial(run_problem, lr=a.lr)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = []
    with Pool(a.procs) as pool:
        for rs in pool.imap_unordered(fn, jobs):
            rows += rs
            with open(a.out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
