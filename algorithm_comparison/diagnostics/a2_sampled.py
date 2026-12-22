"""Plan sec. 50.120: list the head, sample the rest. Coverage at scale for the fit and the readout, tested on the exact
problems with a small list cap (user, 2026-12-22: "yes, write the brief", then "yes").

Fit       F(z) = E_q[log q - score] (= KL - log Z), exact on the listed sets L plus a sampled remainder:
            F = sum_{L} q (log q - lp) + (1/N) sum_{draws not in L} (q / q0) (log q - lp),   lp = score - log Z^,
          draws from q0 = the fit at the start of a round (component by weight, then each feature by its inclusion
          probability), fixed within the round and reweighted by q / q0, so the objective is smooth (L-BFGS-B as
          a2_listed). Each round relists and redraws (as fit_L relists). q is the untruncated mixture: unlike a2_listed's
          objective, nothing is renormalised on the list. The gain search and the placement stay as in a2_listed (they
          get the listed KL of the fit); the start is chosen by F with a common log Z^ and fresh draws.
Readout   sec. 50.114's hypotheses. Exact part E = L plus the ascent paths from L; draws outside E are classified by their
          own ascent and weighted by p~ / q (stratified importance sampling):
            P(h) = [sum_{E, -> h} p~ + (1/N) sum_{draws not in E, -> h} p~ / q] / [the same without "-> h"].
Arms      listed (a2_listed's build-up at cap c) and sampled (the same build-up with the fit above), both at the same cap.
Usage     (AMVI_RESULTS = the results/amvi folder holding the stored fits)
          a2_sampled.py --check
          a2_sampled.py --calibrate                    (q's mass off the list of the stored fits at each cap; no fitting)
          a2_sampled.py --caps C1 C2 --out ../results/amvi/a2_sampled/sampled.csv [--procs 8] [--only diabetes:11:3]
          a2_sampled.py --analyze ../results/amvi/a2_sampled/sampled.csv
"""
import argparse, csv, glob, os, sys, time
import numpy as np
from scipy.optimize import minimize, check_grad
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2_exact as ax                                       # noqa: E402
import a2_listed as al                                      # noqa: E402
import a2_factorial as af                                   # noqa: E402
import a2_disjoint as dj                                    # noqa: E402  (prep, a2_ref, RES)
import a2_hypotheses as hy                                  # noqa: E402

TARGET = al.TARGET
N_DRAW = 1000
CAP_GRID = (10, 20, 50, 100, 200, 500, 1000)
START_SIZE, N_EACH, N_STEPS = 5, 5, 2000
COMBO = ("int", "noise", "int")


# ------------------------------------------------------------------------------------------------ mixture
def parts(z, K, p):
    th = z[:K * p].reshape(K, p); ph = z[K * p:]
    return -np.logaddexp(0, -th), -np.logaddexp(0, th), ph - logsumexp(ph)


def log_q_rows(G, z, K):
    la, l1a, lpi = parts(z, K, G.shape[1])
    return logsumexp(G @ la.T + (1 - G) @ l1a.T + lpi, axis=1)


def draw(z, K, p, N, rng):
    la, _, lpi = parts(z, K, p)
    k = rng.choice(K, size=N, p=np.exp(lpi) / np.exp(lpi).sum())
    return (rng.random((N, p)) < np.exp(la)[k]).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ objective
def obj_S(z, G, lp, c, K):
    """sum_r c_r q(g_r) (log q(g_r) - lp_r) and its exact gradient; rows G (listed sets with c = 1, then off-list draws
    with c = 1 / (N q0))."""
    p = G.shape[1]
    la, l1a, lpi = parts(z, K, p)
    A = G @ la.T + (1 - G) @ l1a.T + lpi
    lq = logsumexp(A, axis=1); q = np.exp(lq)
    D = lq - lp
    F = float(np.sum(c * q * D))
    R = np.exp(A); u = c * (D + 1.0)
    Ru = R * u[:, None]
    gth = Ru.T @ G - np.exp(la) * Ru.sum(0)[:, None]
    gph = Ru.sum(0) - np.exp(lpi) * float(q @ u)
    return F, np.concatenate([gth.ravel(), gph])


def stratum(keys, T, lz, z, K, rng, N):
    """Rows of the objective: the listed sets (c = 1) and the draws from z outside them (c = 1 / (N q0))."""
    M, lpL = al.rows(keys, T, lz)
    Gd = draw(z, K, T.p, N, rng)
    Gd = Gd[[row.tobytes() not in keys for row in Gd]].astype(float)
    if len(Gd):
        lpD = np.array([T.score(g) for g in Gd.astype(np.uint8)]) - lz
        lq0 = log_q_rows(Gd, z, K)
    else:
        lpD = lq0 = np.zeros(0)
    return M, lpL, Gd, lpD, lq0


def fit_S(z, K, T, cap, rng, N=N_DRAW, target=TARGET):
    """a2_listed.fit_L with the sampled remainder: relist and redraw each round, refit until the list stops growing.
    Returns the LISTED KL of the result (what the gain search expects), the parameters and a record (F_s = the sampled
    objective at the end; ess = smallest effective sample size of the reweighted draws as a share of them; n_off)."""
    p = T.p
    keys, cov = al.list_mixture(z, K, p, target, cap)
    ess_min, n_off = 1.0, []
    for rnd in range(1, al.MAX_ROUNDS + 1):
        for g in keys.values():
            T.score(g)
        Gd = draw(z, K, p, N, rng)                                       # scored before log Z^ is taken
        Gd = Gd[[row.tobytes() not in keys for row in Gd]]
        for g in Gd:
            T.score(g)
        lz = T.logZ()
        M, lpL = al.rows(keys, T, lz)
        Gd = Gd.astype(float)
        lpD = np.array([T.score(g) for g in Gd.astype(np.uint8)]) - lz if len(Gd) else np.zeros(0)
        lq0 = log_q_rows(Gd, z, K) if len(Gd) else np.zeros(0)
        Gall = np.vstack([M, Gd]) if len(Gd) else M
        lp = np.concatenate([lpL, lpD]); c = np.concatenate([np.ones(len(M)), np.exp(-lq0) / N])
        r = minimize(obj_S, z, args=(Gall, lp, c, K), jac=True, method="L-BFGS-B",
                     bounds=[(-25, 25)] * (K * p) + [(-40, 40)] * K,
                     options=dict(maxiter=3000, maxfun=12000, ftol=1e-13, gtol=1e-9))
        z, Fs = r.x, float(r.fun)
        if len(Gd) > 1:
            w = np.exp(log_q_rows(Gd, z, K) - lq0)
            ess_min = min(ess_min, float(w.sum() ** 2 / (w ** 2).sum() / len(w)))
        n_off.append(len(Gd))
        new, cov = al.list_mixture(z, K, p, target, cap)
        add = {k: v for k, v in new.items() if k not in keys}
        if not add:
            break
        keys.update(add)
    M, lpL = al.rows(keys, T, lz)
    F_list = float(al.a2_obj_L(z, M, lpL, K)[0])
    left = 1.0 - float(np.exp(ax.log_q(z, M, K)).sum())
    fit_S.keys = keys
    return F_list, z, dict(rounds=rnd, n_list=len(M), cov=cov, left=left, lz=lz, grew=bool(add), F_s=Fs, ess=ess_min,
                           n_off=int(np.median(n_off)))


def F_est(z, K, T, cap, lz, rng, N=N_DRAW):
    """The sampled objective of z on its own list at a given log Z^ (to choose among starts on one footing)."""
    keys, _ = al.list_mixture(z, K, T.p, TARGET, cap)
    M, lpL, Gd, lpD, lq0 = stratum(keys, T, lz, z, K, rng, N)
    G = np.vstack([M, Gd]) if len(Gd) else M
    return obj_S(z, G, np.concatenate([lpL, lpD]), np.concatenate([np.ones(len(M)), np.exp(-lq0) / N]), K)[0]


class ListedFit:
    def __init__(self, cap):
        self.cap, self.keys = cap, None

    def __call__(self, z, K, T):
        out = al.fit_L(z, K, T, TARGET, self.cap); self.keys = al.fit_L.keys
        return out


class SampledFit:
    def __init__(self, cap, rng, N=N_DRAW):
        self.cap, self.rng, self.N, self.keys = cap, rng, N, None

    def __call__(self, z, K, T):
        out = fit_S(z, K, T, self.cap, self.rng, self.N); self.keys = fit_S.keys
        return out


def build(z0, K, T, A, rng, cap, fitter, n_steps=N_STEPS, start_size=START_SIZE):
    """a2_listed.l_build with the fit as a parameter (ListedFit(cap) reproduces l_build at that cap: check Z0)."""
    p = T.p; th0 = z0[:K * p].reshape(K, p)
    sc = al.mh_search_f(T.score, p, al.start_set(th0[0], start_size), A, rng, n_steps)
    g, _ = max(sc.values(), key=lambda x: x[1])
    lz = T.logZ()
    def kl_of(c, force=False):
        m, _, complete = al.list_component(al.logit_start(g, c), TARGET, cap)
        if not complete and not force:
            return None
        lp = np.array([T.score(r) for r in m]) - lz
        lq = al.lq_trunc(np.concatenate([al.logit_start(g, c), [0.0]]), m.astype(float), 1)
        return float(np.exp(lq) @ (lq - lp))
    fs = al.first_start(g, kl_of)
    if fs is None:
        fs = (al.SHARP[-1], kl_of(al.SHARP[-1], force=True))
    c, Fs = fs
    F, z, info = fitter(np.concatenate([al.logit_start(g, c), [0.0]]), 1, T)
    rec = [dict(F=F, F_start=Fs, sharp=c, **info)]
    for k in range(1, K):
        g, r = al.under_covered_L(z, k, T, F, info["lz"], fitter.keys, al.start_set(th0[k], start_size), A, rng, n_steps)
        th = z[:k * p].reshape(k, p); lw = z[k * p:] - logsumexp(z[k * p:])
        t, rho, r["F_start"], r["F_rest"], r["gain_rest"], r["sharp"] = al.place_L(th, np.exp(lw), g, T, TARGET, cap)
        z1 = np.concatenate([th.ravel(), t, np.maximum(lw + np.log(1 - rho), -39.0), [np.log(rho)]])
        F, z, info = fitter(z1, k + 1, T)
        rec.append(dict(F=F, **r, **info))
    return F, z, rec


# ------------------------------------------------------------------------------------------------ readout
def readout_S(lpc, z, K, p, Lrows, rng, N=N_DRAW):
    """Stratified readout: exact on L plus the ascent paths from L, draws outside weighted by p~ / q."""
    _, root, U, nt = hy.readout(lpc, hy.codes_of(Lrows), p)
    num = {}
    for u in U.tolist():
        num[root[u]] = num.get(root[u], 0.0) + float(np.exp(lpc[u]))
    Gd = draw(z, K, p, N, rng); cd = hy.codes_of(Gd)
    inside = set(U.tolist()); off = np.array([i for i, c in enumerate(cd.tolist()) if c not in inside], int)
    n_off, nt2 = len(off), 0
    if n_off:
        _, root2, _, nt2 = hy.readout(lpc, cd[off], p)
        lw = lpc[cd[off]] - log_q_rows(Gd[off].astype(float), z, K)
        for c, w in zip(cd[off].tolist(), np.exp(lw) / N):
            num[root2[c]] = num.get(root2[c], 0.0) + float(w)
    tot = sum(num.values())
    return {h: v / tot for h, v in num.items()}, nt + nt2, n_off


# ------------------------------------------------------------------------------------------------ runs
def stored_left(z, K, p, cap):
    keys, _ = al.list_mixture(z, K, p, TARGET, cap)
    L = np.array(list(keys.values()), float)
    return 1.0 - float(np.exp(ax.log_q(z, L, K)).sum())


def calibrate():
    """q's mass off the list of the stored sec. 50.110 fits (chosen start), relisted at each cap. No fitting."""
    out = {}
    for g in (3, 4):
        for ds in ("diabetes", "preterm"):
            for seed in range(11, 21):
                for K in (2, 3, 4):
                    ref, zs = dj.a2_ref(ds, seed, g, K)
                    z = zs[int(ref["lbuild_pick"])]; p = (len(z) - K) // K
                    for cap in CAP_GRID:
                        out.setdefault((5 * g, cap), []).append(stored_left(z, K, p, cap))
    for size in (15, 20):
        print(f"{size} features: " + "; ".join(f"cap {cap}: median {np.median(out[(size, cap)]):.3f} "
                                                f"(q25 {np.quantile(out[(size, cap)], .25):.3f}, q75 {np.quantile(out[(size, cap)], .75):.3f})"
                                                for cap in CAP_GRID))
    print("both sizes: " + "; ".join(f"cap {cap}: {np.median(out[(15, cap)] + out[(20, cap)]):.3f}" for cap in CAP_GRID))


def run_problem(job, caps):
    ds, seed, gsize = job
    t0 = time.perf_counter()
    prob = dj.prep(ds, seed, gsize); p = prob["p"]; ex = prob["ex"]; model = prob["model"]; Xs = prob["Xs"]
    M = ex["masks"].astype(float); lpx = ex["logprob"]
    lpc = hy.by_code(ex); ex_h, _ = hy.exact_hyp(lpc)
    A = np.abs(np.nan_to_num(np.corrcoef(Xs, rowvar=False))); np.fill_diagonal(A, 0.0)
    rows = []
    for K in (2, 3, 4):
        rng0 = np.random.default_rng((50081, seed, len(ds), gsize))
        rand = [np.concatenate([rng0.normal(0, 2, K * p), np.zeros(K)]) for _ in range(N_EACH)]
        srng = lambda i: np.random.default_rng((50101, seed, len(ds), gsize, K, i))
        for cap in caps:
            for arm in ("listed", "sampled"):
                T = af.FTarget(model); res = []
                for i in range(N_EACH):
                    fitter = ListedFit(cap) if arm == "listed" else \
                        SampledFit(cap, np.random.default_rng((50120, seed, len(ds), gsize, K, i, cap)))
                    t1 = time.perf_counter()
                    F, z, rec = build(rand[i], K, T, A, srng(i), cap, fitter)
                    lq = ax.log_q(z, M, K)
                    res.append(dict(z=z, rec=rec, kl=float(np.exp(lq) @ (lq - lpx)), sec=time.perf_counter() - t1))
                lz = T.logZ()
                crit = [al.listed_kl(r["z"], K, T, lz, TARGET, cap) if arm == "listed" else
                        F_est(r["z"], K, T, cap, lz, np.random.default_rng((50120, seed, len(ds), gsize, K, i, cap, 1)))
                        for i, r in enumerate(res)]
                pick = int(np.argmin(crit)); z = res[pick]["z"]
                keys, _ = al.list_mixture(z, K, p, TARGET, cap); L = np.array(list(keys.values()))
                if arm == "listed":
                    ro, _, _, nt = hy.readout(lpc, hy.codes_of(L), p); n_off = 0
                else:
                    ro, nt, n_off = readout_S(lpc, z, K, p, L, np.random.default_rng((50120, seed, len(ds), gsize, K, cap, 2)))
                err, missed = hy.fit_error(ex_h, ro)
                steps = [s for r in res for s in r["rec"]]
                rows.append(dict(
                    family=f"planted{p}", dataset=ds, seed=seed, p=p, K=K, cap=cap, arm=arm,
                    kl=res[pick]["kl"], kl_starts=";".join(f"{r['kl']:.4f}" for r in res), pick=pick,
                    left=stored_left(z, K, p, cap), left_max=max(s["left"] for s in steps),
                    err=err, ok=int(err <= hy.TOL), n_missed=len(missed), missed_mass=sum(ex_h[m] for m in missed),
                    ex_n_major=sum(v >= hy.MAJOR for v in ex_h.values()),
                    ro_major=";".join(f"{v:.3f}:{hy.fmt(m, p)}" for m, v in sorted(ro.items(), key=lambda x: -x[1]) if v >= hy.MAJOR),
                    ro_all=";".join(f"{v:.5f}:{hy.fmt(m, p)}" for m, v in sorted(ro.items(), key=lambda x: -x[1]) if v >= hy.KEEP),
                    ex_all=";".join(f"{v:.5f}:{hy.fmt(m, p)}" for m, v in sorted(ex_h.items(), key=lambda x: -x[1]) if v >= hy.KEEP),
                    ess_min=min((s["ess"] for s in steps if "ess" in s), default=np.nan),
                    n_off_med=float(np.median([s["n_off"] for s in steps])) if arm == "sampled" else 0.0,
                    readout_off=n_off, touched=nt, n_scored=len(T.cache), rounds_max=max(s["rounds"] for s in steps),
                    sec=sum(r["sec"] for r in res)))
                r = rows[-1]
                print(f"{ds} {seed} p {p} K {K} cap {cap} {arm}: KL {r['kl']:.4f} | off-list {r['left']:.3f} | readout err "
                      f"{r['err']:.3f} missed {r['n_missed']} | ess {r['ess_min']:.2f} | {r['sec']:.0f}s", flush=True)
    print(f"{ds} {seed} g{gsize} done in {time.perf_counter() - t0:.0f}s", flush=True)
    return rows


# ------------------------------------------------------------------------------------------------ analysis
def best_known(ds, seed, gsize, K):
    """Sec. 50.110's reference: min of sec. 50.104's lbuild, buildw, brepw, post and sec. 50.110's lbuild."""
    vals = []
    for f in sorted(glob.glob(os.path.join(dj.RES, "a2_factorial", f"A2X_g{gsize}_K{K}_{ds}*.csv"))):   # as --startcheck
        for r in csv.DictReader(open(f)):
            if r["combo"] == af.name(COMBO) and int(r["seed"]) == seed:
                vals += [float(r[k]) for k in ("lbuild_kl", "buildw_kl", "brepw_kl", "post_kl") if r.get(k) not in (None, "")]
    assert vals, f"no sec. 50.104 reference for {ds} {seed} g{gsize} K {K}"
    ref, _ = dj.a2_ref(ds, seed, gsize, K)
    vals.append(float(ref["lbuild_kl"]))
    return min(vals)


def analyze(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("kl", "err", "left", "missed_mass", "ess_min", "sec", "n_off_med"):
            r[k] = float(r[k])
        for k in ("seed", "p", "K", "cap", "ok", "n_missed", "ex_n_major"):
            r[k] = int(float(r[k]))
    ref = {}
    for r in rows:
        key = (r["dataset"], r["seed"], r["p"], r["K"])
        if key not in ref:
            ref[key] = best_known(r["dataset"], r["seed"], r["p"] // 5, r["K"])
    for r in rows:
        key = (r["dataset"], r["seed"], r["p"], r["K"])
        ref[key] = min(ref[key], r["kl"])                                 # best known includes this test's fits
    caps = sorted({r["cap"] for r in rows}); verdict = {}
    for cap in caps:
        res = {}
        for arm in ("listed", "sampled"):
            R = [r for r in rows if r["cap"] == cap and r["arm"] == arm]
            r1 = {}
            for size in (15, 20):
                S = [r for r in R if r["p"] == size]
                hits = sum(r["kl"] - ref[(r["dataset"], r["seed"], r["p"], r["K"])] <= 0.02 for r in S)
                byK = {K: sum(r["kl"] - ref[(r["dataset"], r["seed"], r["p"], r["K"])] <= 0.02 for r in S if r["K"] == K) for K in (2, 3, 4)}
                r1[size] = (hits, len(S))
                print(f"cap {cap} {arm:7s} {size} features: within 0.02 of best known {hits} of {len(S)} (K {byK}); off-list "
                      f"median {np.median([r['left'] for r in S]):.3f}; readout within 0.02 {sum(r['ok'] for r in S)} of {len(S)}, "
                      f"missed {sum(r['n_missed'] for r in S)}; ess min {np.nanmin([r['ess_min'] for r in S]) if arm == 'sampled' else float('nan'):.2f}; "
                      f"sec median {np.median([r['sec'] for r in S]):.0f}")
            # K rule (sec. 50.116) over the 40 problems
            probs = {}
            for r in R:
                probs.setdefault((r["dataset"], r["seed"], r["p"]), {})[r["K"]] = r
            st, acc, big = 0, 0, 0
            for key, Q in probs.items():
                ro = {K: hy.parse_all(Q[K]["ro_all"]) for K in Q}; ex = hy.parse_all(Q[2]["ex_all"])
                k = 2 if hy.change(ro[2], ro[3]) <= hy.TOL else 3 if hy.change(ro[3], ro[4]) <= hy.TOL else None
                if k:
                    st += 1; acc += Q[k]["ok"]
                    big += any(v >= hy.BIG and h not in ro[k] for h, v in ex.items())
            r2 = st > 0 and acc >= 0.9 * st and big == 0
            print(f"cap {cap} {arm:7s} K rule: {st} of {len(probs)} stop; {acc} of {st} within 0.02; stops missing a hypothesis "
                  f">= {hy.BIG}: {big} -> {'meets' if r2 else 'fails'} sec. 50.116's rule")
            res[arm] = (all(h >= 54 and n == 60 for h, n in r1.values()), r2)
        informative = not all(res["listed"])
        verdict[cap] = ("PASS" if all(res["sampled"]) else "FAIL") + ("" if informative else " (not informative: listed only passes too)")
        print(f"==== cap {cap}: listed only rule 1 {'pass' if res['listed'][0] else 'fail'}, K rule {'meets' if res['listed'][1] else 'fails'}; "
              f"sampled rule 1 {'pass' if res['sampled'][0] else 'fail'}, K rule {'meets' if res['sampled'][1] else 'fails'} -> {verdict[cap]}\n")
    print("VERDICT", verdict)


# ------------------------------------------------------------------------------------------------ checks
def checks():
    ok = {}
    # Z0: the parameterised build-up with the listed fit reproduces sec. 50.110's stored fit (diabetes 11, K 2, 15 features)
    prob = dj.prep("diabetes", 11, 3); p = prob["p"]; ex = prob["ex"]; M = ex["masks"].astype(float); lpx = ex["logprob"]
    A = np.abs(np.nan_to_num(np.corrcoef(prob["Xs"], rowvar=False))); np.fill_diagonal(A, 0.0)
    K = 2; rng0 = np.random.default_rng((50081, 11, len("diabetes"), 3))
    rand = [np.concatenate([rng0.normal(0, 2, K * p), np.zeros(K)]) for _ in range(N_EACH)]
    T = af.FTarget(prob["model"]); kls = []
    for i in range(N_EACH):
        _, z, _ = build(rand[i], K, T, A, np.random.default_rng((50101, 11, len("diabetes"), 3, K, i)), al.CAP, ListedFit(al.CAP))
        lq = ax.log_q(z, M, K); kls.append(float(np.exp(lq) @ (lq - lpx)))
    ref, _ = dj.a2_ref("diabetes", 11, 3, 2)
    stored = [float(x) for x in ref["lbuild_kl_starts"].split(";")]
    ok["Z0"] = np.allclose(np.round(kls, 4), stored, atol=1e-4)
    print(f"Z0 listed build-up at cap 5000 vs stored sec. 50.110 fit: {['%.4f' % x for x in kls]} vs {ref['lbuild_kl_starts']} "
          f"-> {'pass' if ok['Z0'] else 'FAIL'}")
    # Z1: every set listed -> the objective is the exact KL, gradient = a2_obj's
    z = np.concatenate([np.random.default_rng(3).normal(0, 2, 3 * p), np.array([0.3, -0.2, 0.1])])
    F, g = obj_S(z, M, lpx, np.ones(len(M)), 3)
    Fa, ga = ax.a2_obj(z, M, lpx, 3)
    ok["Z1"] = abs(F - Fa) < 1e-9 and np.max(np.abs(g - ga)) < 1e-7
    print(f"Z1 every set listed: objective {F:.10f} vs exact KL {Fa:.10f}; max gradient diff {np.max(np.abs(g - ga)):.1e} -> "
          f"{'pass' if ok['Z1'] else 'FAIL'}")
    # Z2: empty list, many draws: estimate of F (lp = log posterior) vs exact, within 4 Monte Carlo standard errors
    Nb = 200_000; G = draw(z, 3, p, Nb, np.random.default_rng(4)).astype(float)
    codes = hy.codes_of(G.astype(np.uint8)); lpc = hy.by_code(ex)
    lq0 = log_q_rows(G, z, 3); terms = lq0 - lpc[codes]                  # c q = 1/N at z = z0
    est, se = float(terms.mean()), float(terms.std() / np.sqrt(Nb))
    Fo, _ = obj_S(z, G, lpc[codes], np.exp(-lq0) / Nb, 3)
    ok["Z2"] = abs(est - Fa) < 4 * se and abs(Fo - est) < 1e-9
    print(f"Z2 empty list, {Nb} draws: estimate {est:.4f} +- {se:.4f} vs exact {Fa:.4f} -> {'pass' if ok['Z2'] else 'FAIL'}")
    # Z3: gradient of the mixed objective (partial list + reweighted draws, z != z0) by finite differences
    keys, _ = al.list_mixture(z, 3, p, TARGET, 20); L = np.array(list(keys.values()), float)
    Gd = draw(z, 3, p, 500, np.random.default_rng(5)); Gd = Gd[[r.tobytes() not in keys for r in Gd]].astype(float)
    Gall = np.vstack([L, Gd]); lpa = lpc[hy.codes_of(Gall.astype(np.uint8))]
    cc = np.concatenate([np.ones(len(L)), np.exp(-log_q_rows(Gd, z, 3)) / 500])
    z2 = z + np.random.default_rng(6).normal(0, 0.3, len(z))
    err = check_grad(lambda x: obj_S(x, Gall, lpa, cc, 3)[0], lambda x: obj_S(x, Gall, lpa, cc, 3)[1], z2, epsilon=1e-6)
    gn = np.linalg.norm(obj_S(z2, Gall, lpa, cc, 3)[1])
    ok["Z3"] = err / max(gn, 1e-12) < 1e-4
    print(f"Z3 gradient vs finite differences: |diff| {err:.2e}, |grad| {gn:.2e} -> {'pass' if ok['Z3'] else 'FAIL'}")
    # Z4: every set in the exact part -> the stratified readout equals the exact one
    ex_h, _ = hy.exact_hyp(lpc)
    ro, nt, n_off = readout_S(lpc, z, 3, p, ex["masks"], np.random.default_rng(7))
    d = max(abs(ro.get(h, 0) - ex_h.get(h, 0)) for h in set(ro) | set(ex_h))
    ok["Z4"] = d < 1e-10 and n_off == 0
    print(f"Z4 every set exact: max |diff| {d:.1e}, draws outside {n_off} -> {'pass' if ok['Z4'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--caps", type=int, nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--analyze")
    a = ap.parse_args()
    if a.check:
        checks(); return
    if a.calibrate:
        calibrate(); return
    if a.analyze:
        analyze(a.analyze); return
    from functools import partial
    from multiprocessing import Pool
    jobs = [(d, s, g) for g in (4, 3) for d in ("diabetes", "preterm") for s in range(11, 21)]
    if a.only:
        jobs = [(d, int(s), int(g)) for d, s, g in (x.split(":") for x in a.only)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = []
    with Pool(a.procs) as pool:
        for rs in pool.imap_unordered(partial(run_problem, caps=a.caps), jobs):
            rows += rs
            with open(a.out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
