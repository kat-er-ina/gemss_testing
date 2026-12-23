"""Plan sec. 50.124: the battery (p 220 / 487 > n) with the adopted fit and the stratified readout (user, 2026-12-22: "go").

Problems  a2_battery's (sec. 50.108): diabetes (n 132, p 220), preterm (n 149, p 487), semireg labels, replicates 1-10
          (11 = development, for the pilot); Mai et al.'s model (noise and rate integrated, m 5), slab tied or width 1.
Fit       a2_sampled.build with a2_rb.RBFit (listed fit at cap 200, then the Adam phase with Liu et al.'s estimator;
          learning rate 0.2, 300 draws per iteration), K 12, 5 starts from sec. 50.108's random vectors, searches started
          from the 5 largest entries; the start chosen by Liu et al.'s estimate of E_q[log q - score] (2,000 draws).
Readouts  (a) the battery's (live components, found, union; posterior noise) on the chosen fit, comparable with
          sec. 50.108; (b) the stratified hypothesis readout (sec. 50.120) through the scorer, no enumeration: exact part =
          the listed sets plus their steepest-ascent paths (every single flip scored), N draws from q outside it
          classified by their own ascent and weighted by p~ / q; bootstrap standard errors over the draws. Hypotheses
          >= 0.05 are major; found / union over their union, as the battery's. Since 2026-12-23 (sec. 50.129) the draws
          come from AMIS (4,000 draws: 2,000 from the defensive mixture, then 5 adaptive rounds of 400; sec. 50.127);
          the bootstrap standard errors are approximate (they ignore the adaptation; coverage 0.85 in sec. 50.128).
K path    (reported, no rule) the readout after every build-up step k = 2..K of the start with the lowest estimate at k;
          the K rule along that path (smallest k whose readout changes no hypothesis by more than 0.02 at k + 1).
Compare   (--compare, after both batteries finish) Liu et al.'s estimate (2,000 draws) for this fit and sec. 50.108's
          stored fit of the same problem, on the same model.
Usage     a2_battery_rb.py --check                                        (B1-B3, exact problems)
          a2_battery_rb.py --dataset preterm --reps 11 --slab noise --n-each 1 --out A2R_x.csv   (pilot)
          a2_battery_rb.py --dataset diabetes --reps 3 --slab one --out A2R_diabetes_one_r3.csv [--resume]
          a2_battery_rb.py --compare <dir new> <dir sec. 50.108> --out compare.csv
          a2_battery_rb.py --analyze <dir new> --compare-csv compare.csv
"""
import argparse, csv, glob, json, os, sys, time
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2_exact as ax                                       # noqa: E402
import a2_listed as al                                      # noqa: E402
import a2_factorial as af                                   # noqa: E402
import a2_hypotheses as hy                                  # noqa: E402
import a2_sampled as sa                                     # noqa: E402
import a2_rb as rb                                          # noqa: E402
import a2_battery as bt                                     # noqa: E402

CAP, LR, N_READ, N_BOOT = 200, 0.2, 1000, 200
N_AMIS, AMIS_ROUNDS = 4000, 5                # the readout adopted 2026-12-23 (sec. 50.128-50.129)
MAJOR, KEEP, TOL = hy.MAJOR, 0.01, hy.TOL
REF = bt.REF


# ------------------------------------------------------------------------------------------------ readout through the scorer
class Climber:
    """Steepest ascent over feature sets through the scorer T (sets as uint8 rows, keyed by bytes): a set moves to its
    most probable single-flip neighbour while that is more probable (ties: lowest feature index, as
    a2_hypotheses.readout). parent and root are kept across calls, so later readouts reuse earlier climbs."""
    def __init__(self, T, p):
        self.T, self.p, self.parent, self.root, self.n_scored_nb = T, p, {}, {}, 0
        self.idx = np.arange(p)

    def _step(self, g):
        k = g.tobytes()
        if k in self.parent:
            return np.frombuffer(self.parent[k], np.uint8)
        nb = np.repeat(g[None], self.p, 0); nb[self.idx, self.idx] ^= 1
        v = np.array([self.T.score(r) for r in nb]); self.n_scored_nb += self.p
        j = int(np.argmax(v))
        nxt = nb[j] if v[j] > self.T.score(g) else g
        self.parent[k] = nxt.tobytes()
        return nxt

    def climb(self, g):
        """Root (bytes) of g; every set on the path gets its parent and root."""
        g = np.asarray(g, np.uint8); path = []
        while True:
            k = g.tobytes()
            if k in self.root:
                r = self.root[k]; break
            path.append(k)
            nxt = self._step(g)
            if nxt.tobytes() == k:
                r = k; break
            g = nxt
        for k in path:
            self.root[k] = r
        return r

    def exact_part(self, rows):
        """U = the supplied sets plus their ascent paths (keys), each with its root."""
        U = {}
        for g in rows:
            g = np.asarray(g, np.uint8)
            while True:
                k = g.tobytes()
                if k in U:
                    break
                r = self.climb(g); U[k] = r
                nxt = np.frombuffer(self.parent[k], np.uint8)
                if nxt.tobytes() == k:
                    break
                g = nxt
        return U


def log_q_flat(G, z, K, eps):
    """log density of q_eps = q followed by flipping each feature with probability eps (inclusion (1 - 2 eps) a + eps)."""
    la, _, lpi = sa.parts(z, K, G.shape[1])
    a = (1 - 2 * eps) * np.exp(la) + eps
    return logsumexp(G @ np.log(a).T + (1 - G) @ np.log1p(-a).T + lpi, axis=1)


def draw_proposal(z, K, p, N, rng, defensive=None):
    """N draws from q, or from the defensive mixture (1 - lam) q + lam q_eps (defensive = (lam, eps)); returns the draws
    and the proposal's log density at them (None for q alone: the caller computes it on the off-list draws only)."""
    Gd = sa.draw(z, K, p, N, rng)
    if defensive is None:
        return Gd, None
    lam, eps = defensive
    fl = rng.random(N) < lam
    Gd[fl] ^= (rng.random((int(fl.sum()), p)) < eps).astype(np.uint8)
    G = Gd.astype(float)
    return Gd, np.logaddexp(np.log1p(-lam) + sa.log_q_rows(G, z, K), np.log(lam) + log_q_flat(G, z, K, eps))


def bmix_logpdf(G, LA, L1A, lw):
    """log density of a mixture of product Bernoullis (log inclusion LA, log exclusion L1A: (J, p); log weights lw)."""
    return logsumexp(G @ LA.T + (1 - G) @ L1A.T + lw, axis=1)


def bmix_draw(LA, lw, N, rng):
    j = rng.choice(len(lw), size=N, p=np.exp(lw - logsumexp(lw)))
    return (rng.random((N, LA.shape[1])) < np.exp(LA)[j]).astype(np.uint8)


def weighted_em(G, w, A, lw, lo, n_iter=50, tol=1e-8):
    """Weighted EM for a mixture of product Bernoullis: maximise sum_i w_i log Q(g_i) (Cornuet et al.'s KL(Pi || Q)
    criterion); inclusion probabilities kept in [lo, 1 - lo] (the constrained maximiser of each concave coordinate
    term). Components that lose all responsibility get weight zero. Returns A, log weights."""
    w = w / w.sum(); prev = -np.inf
    for _ in range(n_iter):
        L = G @ np.log(A).T + (1 - G) @ np.log1p(-A).T + lw
        ll = logsumexp(L, axis=1); obj = float(w @ ll)
        R = np.exp(L - ll[:, None]) * w[:, None]; nk = R.sum(0)
        live = nk > 1e-12
        A = A.copy(); A[live] = np.clip((R[:, live].T @ G) / nk[live, None], lo, 1 - lo)
        with np.errstate(divide="ignore"):
            lw = np.where(live, np.log(np.maximum(nk, 1e-300)), -np.inf)
        lw = lw - logsumexp(lw)
        if obj - prev < tol:
            break
        prev = obj
    return A, lw


def amis_draws(T, U, z, K, p, N, rng, rounds=5, lam=0.5, info=None):
    """Sec. 50.127: AMIS (Cornuet et al. 2012, Algorithm 1) for the draws outside the exact part U. Q_0 = the defensive
    mixture (1 - lam) q + lam q_eps (eps 1/p) as 2K product Bernoullis, N_0 = N / 2; then `rounds` rounds of equal size,
    each proposal fitted by weighted EM (started at the previous one, probabilities in [1/p, 1 - 1/p]) on all draws
    outside U with deterministic-mixture weights. Returns the draws and log of sum_l N_l Q_l(g) / N at every draw."""
    eps = 1.0 / p
    la, l1a, lpi = sa.parts(z, K, p)
    ae = (1 - 2 * eps) * np.exp(la) + eps
    props = [(np.vstack([la, np.log(ae)]), np.vstack([l1a, np.log1p(-ae)]),
              np.concatenate([np.log1p(-lam) + lpi, np.log(lam) + lpi]))]
    sizes = [N // 2] + [(N - N // 2) // rounds] * rounds
    sizes[-1] += N - sum(sizes)
    G = np.zeros((0, p), np.uint8); ldens = []                      # ldens[l]: log Q_l at every draw so far
    for t, Nt in enumerate(sizes):
        LA, L1A, lw = props[t]
        G = np.vstack([G, bmix_draw(LA, lw, Nt, rng)]); Gf = G.astype(float)
        ldens = [bmix_logpdf(Gf, *pr) for pr in props[:t + 1]]
        ldel = logsumexp(np.array([np.log(n) + ld for n, ld in zip(sizes[:t + 1], ldens)]), axis=0) - np.log(sum(sizes[:t + 1]))
        if t == len(sizes) - 1:
            break
        off = np.array([g.tobytes() not in U for g in G])
        nxt = props[t]
        if off.any():
            lt = np.array([T.score(g) for g in G[off]]) - ldel[off]
            w = np.exp(lt - lt.max())
            A, lwn = weighted_em(Gf[off], w, np.exp(props[t][0]), props[t][2], eps)
            nxt = (np.log(A), np.log1p(-A), lwn)
        props.append(nxt)
    if info is not None:
        info["props"] = props; info["sizes"] = sizes
    return G, ldel


def readout_scaled(T, cl, z, K, p, rows, rng, N=N_READ, n_boot=N_BOOT, defensive=None, diag=None, amis=None):
    """Stratified readout (sec. 50.120's formula) through the scorer. Returns dict root(bytes) -> probability, dict
    root -> bootstrap standard error, the number of draws outside the exact part, |U|. defensive = (lam, eps): the draws
    outside the exact part come from (1 - lam) q + lam q_eps and are weighted by p~ / that (sec. 50.125). diag (dict):
    filled with the Kish effective-sample fraction of the off-list weights and the largest weight's share. amis = number
    of adaptive rounds (sec. 50.127; draws and weights from amis_draws)."""
    U = cl.exact_part(rows)
    keys = list(U)
    sc = np.array([T.score(np.frombuffer(k, np.uint8)) for k in keys]); c0 = float(sc.max())
    exact = {}
    for k, s in zip(keys, sc):
        exact[U[k]] = exact.get(U[k], 0.0) + float(np.exp(s - c0))
    if amis:
        Gd, lprop = amis_draws(T, U, z, K, p, N, rng, rounds=amis)
    else:
        Gd, lprop = draw_proposal(z, K, p, N, rng, defensive)
    off = [i for i, g in enumerate(Gd) if g.tobytes() not in U]
    roots, w = [], np.zeros(N)
    if off:
        lq = sa.log_q_rows(Gd[off].astype(float), z, K) if lprop is None else lprop[off]
        for j, i in enumerate(off):
            roots.append(cl.climb(Gd[i]))
            w[i] = float(np.exp(T.score(Gd[i]) - c0 - lq[j]))
    lab = {}
    root_of = np.full(N, -1)
    for j, i in enumerate(off):
        root_of[i] = lab.setdefault(roots[j], len(lab))
    hyps = list(set(exact) | set(lab))
    E = np.array([exact.get(h, 0.0) for h in hyps])
    col = np.array([lab.get(h, len(lab)) for h in hyps])               # len(lab): no draws (a zero slot)

    def probs(idx):
        D = np.zeros(len(lab) + 1)
        sel = root_of[idx] >= 0
        np.add.at(D, root_of[idx][sel], w[idx][sel])
        num = E + D[col] / N
        return num / num.sum()

    P = probs(np.arange(N))
    if diag is not None:
        wo = w[off] if off else np.zeros(1)
        diag["ess"] = float(wo.sum() ** 2 / max(len(wo) * (wo ** 2).sum(), 1e-300)) if wo.any() else 1.0
        diag["wmax"] = float(wo.max() / wo.sum()) if wo.any() else 0.0
    se = np.array([probs(rng.integers(0, N, N)) for _ in range(n_boot)]).std(0) if off and n_boot else np.zeros(len(hyps))
    return ({h: float(v) for h, v in zip(hyps, P)}, {h: float(s) for h, s in zip(hyps, se)}, len(off), len(U))


def hyp_str(P, SE, p, keep=KEEP):
    feats = lambda h: "-".join(map(str, np.flatnonzero(np.frombuffer(h, np.uint8))))
    return ";".join(f"{v:.5f}+{SE.get(h, 0.0):.5f}:{feats(h)}" for h, v in sorted(P.items(), key=lambda x: -x[1]) if v >= keep)


def parse_hyp(s):
    out = {}
    for x in str(s).split(";"):
        if x:
            v, f = x.split(":"); out[f] = float(v.split("+")[0])
    return out


def hyp_found(P, R, eff):
    maj = [np.flatnonzero(np.frombuffer(h, np.uint8)) for h, v in P.items() if v >= MAJOR]
    union = set().union(*map(set, maj)) if maj else set()
    found = int(sum(any(abs(R[e, j]) >= 0.9 for j in union) for e in eff))
    return dict(n_major=len(maj), union_h=len(union), found_h=found, found_exact_h=len(union & set(eff)))


# ------------------------------------------------------------------------------------------------ fit
class PathFit(rb.RBFit):
    """rb.RBFit that keeps the fit after every build-up step (k components)."""
    def __init__(self, cap, lr, rng):
        super().__init__(cap, lr, rng, exact=None); self.path = {}

    def __call__(self, z, K, T):
        F, z, info = super().__call__(z, K, T)
        self.path[K] = z.copy()
        return F, z, info


def run(dataset, rep, K, slab, n_each=5, n_steps=2000, m=5, start_size=5, cap=CAP, lr=LR, path_rule=True):
    X, y, sigma, eff, R = bt.battery(dataset, rep)
    n, p = X.shape
    model = af.Model(X, y, sigma, "int", slab, "int", m)
    T = af.FTarget(model)
    A = np.abs(R); np.fill_diagonal(A, 0.0)
    rng = np.random.default_rng((50108, rep, len(dataset), K))                # sec. 50.108's random vectors
    rand = [np.concatenate([rng.normal(0, 2, K * p), np.zeros(K)]) for _ in range(n_each)]
    t0 = time.perf_counter(); res = []
    for i in range(n_each):
        t1 = time.perf_counter()
        fitter = PathFit(cap, lr, np.random.default_rng((50124, rep, len(dataset), K, i)))
        F, z, rc = sa.build(rand[i], K, T, A, np.random.default_rng((50108, rep, len(dataset), K, i)), cap, fitter,
                            n_steps, start_size)
        res.append(dict(z=z, steps=rc, path=fitter.path, sec=time.perf_counter() - t1))
        print(f"  start {i}: {res[-1]['sec']:.0f}s, iters {[s['iters'] for s in rc]}", flush=True)
    sec_fit = time.perf_counter() - t0
    erng = lambda k, i: np.random.default_rng((50124, rep, len(dataset), k, i, 1))
    Fe = [rb.F_eval(r["z"], K, T, cap, erng(K, i)) for i, r in enumerate(res)]
    pick = int(np.argmin([f for f, _ in Fe])); z = res[pick]["z"]
    alpha, lw, ro = bt.readout(z, K, p, R, eff)
    nv = bt.noise_q(alpha, lw, model, np.random.default_rng((50108, rep, len(dataset), K, 99)))
    # stratified hypothesis readout at K and along the path
    t2 = time.perf_counter(); cl = Climber(T, p); path_ro = {}
    ks = range(2, K + 1) if path_rule else [K]
    for k in ks:
        if k == K:
            zk, ik = z, pick
        else:
            fk = [rb.F_eval(r["path"][k], k, T, cap, erng(k, i))[0] for i, r in enumerate(res)]
            ik = int(np.argmin(fk)); zk = res[ik]["path"][k]
        keys, _ = al.list_mixture(zk, k, p, al.TARGET, cap)
        t3 = time.perf_counter(); dg = {}
        P, SE, n_off, nU = readout_scaled(T, cl, zk, k, p, list(keys.values()),
                                          np.random.default_rng((50124, rep, len(dataset), k, 2)), N_AMIS,
                                          amis=AMIS_ROUNDS, diag=dg)
        path_ro[k] = dict(start=ik, ro=hyp_str(P, SE, p), n_off=n_off, U=nU, ess=dg["ess"],
                          sec=time.perf_counter() - t3)
        if k == K:
            PK, SEK, offK, UK = P, SE, n_off, nU
        print(f"  readout k {k}: start {ik}, {sum(v >= MAJOR for v in P.values())} major, |U| {nU}, draws outside {n_off}, "
              f"ESS {dg['ess']:.2f}, {path_ro[k]['sec']:.0f}s ({time.perf_counter() - t2:.0f}s so far, "
              f"{len(T.cache)} sets scored)", flush=True)
    sec_ro = time.perf_counter() - t2
    kstop = None
    if path_rule:
        for k in range(2, K):
            if hy.change(parse_hyp(path_ro[k]["ro"]), parse_hyp(path_ro[k + 1]["ro"])) <= TOL:
                kstop = k; break
    st = [s for r in res for s in r["steps"]]
    hf = hyp_found(PK, R, eff)
    row = dict(dataset=dataset, rep=rep, K=K, slab=slab, m_prior=m, start_size=start_size, cap=cap, lr=lr,
               n=n, p=p, sigma_true=sigma, planted="-".join(map(str, eff)), pick=pick,
               F_eval=Fe[pick][0], F_eval_se=Fe[pick][1], F_eval_starts=";".join(f"{f:.4f}" for f, _ in Fe),
               noise_sd_q=float(np.sqrt(nv)), noise_ratio_q=float(np.sqrt(nv)) / sigma,
               **ro, **hf, hyp=hyp_str(PK, SEK, p), readout_off=offK, readout_U=UK,
               max_se_major=max((SEK[h] for h, v in PK.items() if v >= MAJOR), default=0.0), ess_K=path_ro[K]["ess"],
               sec_readout_K=path_ro[K]["sec"],
               kstop_path=-1 if kstop is None else kstop,
               left_pick=res[pick]["steps"][-1]["left"], left_max=max(s["left"] for s in st),
               iters_med=float(np.median([s["iters"] for s in st])), iters_max=max(s["iters"] for s in st),
               n_scored=len(T.cache), sec_fit=sec_fit, sec_readout=sec_ro, sec=time.perf_counter() - t0,
               sec_starts=";".join(f"{r['sec']:.0f}" for r in res))
    rec = dict(z=[round(float(v), 6) for v in z],
               path={str(k): v for k, v in path_ro.items()},
               z_path={str(k): [round(float(v), 6) for v in res[path_ro[k]["start"]]["path"][k]] for k in path_ro},
               steps=[[{k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in s.items()}
                       for s in r["steps"]] for r in res])
    return row, rec


# ------------------------------------------------------------------------------------------------ comparison and analysis
def compare(new_dir, old_dir, out):
    """Liu et al.'s estimate (2,000 draws) of E_q[log q - score] for the new fit and sec. 50.108's stored fit, same model."""
    rows = []
    for f in sorted(glob.glob(os.path.join(new_dir, "A2R_*.json"))):
        tag = os.path.basename(f)[4:-5]; ds, sl, r = tag.split("_"); rep = int(r[1:])
        old = os.path.join(old_dir, f"A2B_{tag}.json")
        if not (1 <= rep <= 10) or not os.path.exists(old):
            continue
        zn = np.array(json.load(open(f))[str(rep)]["z"]); zo = np.array(json.load(open(old))[str(rep)]["z"])
        X, y, sigma, eff, R = bt.battery(ds, rep); p = X.shape[1]; K = len(zn) // (p + 1)
        T = af.FTarget(af.Model(X, y, sigma, "int", sl, "int", 5))
        Fn, sn = rb.F_eval(zn, K, T, CAP, np.random.default_rng((50124, rep, len(ds), 77)))
        Fo, so = rb.F_eval(zo, K, T, CAP, np.random.default_rng((50124, rep, len(ds), 78)))
        rows.append(dict(dataset=ds, slab=sl, rep=rep, F_new=Fn, se_new=sn, F_old=Fo, se_old=so, diff=Fn - Fo,
                         ok=int(Fn - Fo <= 0.02 + 2 * np.hypot(sn, so))))
        print(f"{tag}: new {Fn:.4f} +- {sn:.4f}, sec. 50.108 {Fo:.4f} +- {so:.4f} -> diff {Fn - Fo:+.4f}", flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def analyze(new_dir, compare_csv=None):
    import pandas as pd
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(new_dir, "A2R_*.csv")))], ignore_index=True)
    d = d[d.rep.between(1, 10)]
    pd.set_option("display.width", 250)
    print(f"{len(d)} fits: {d.groupby(['slab', 'dataset']).size().to_dict()}")
    cols = ["found", "union", "live", "found_h", "union_h", "n_major", "max_se_major", "noise_ratio_q", "left_pick",
            "kstop_path", "n_scored", "sec_fit", "sec_readout"]
    print(d.groupby(["slab", "dataset"])[cols].median().round(3).to_string())
    print("hours per job: median / max", round(d.sec.median() / 3600, 2), round(d.sec.max() / 3600, 2))
    cmp = pd.read_csv(compare_csv) if compare_csv and os.path.exists(compare_csv) else None
    verdict = {}
    for sl, g in d.groupby("slab"):
        nr = g.groupby("dataset").noise_ratio_q.median()
        ok_noise = bool(((nr >= 0.67) & (nr <= 1.5)).all()) and len(nr) == 2
        out = {}
        for name, fcol, ucol in (("hypotheses", "found_h", "union_h"), ("live components", "found", "union")):
            f, u = g[fcol].mean(), g[ucol].mean()
            dom = [k for k, (rf, ru) in REF.items() if f <= rf and u >= ru and (f < rf or u > ru)]
            out[name] = not dom
            print(f"slab {sl} {name}: found {f:.2f}, union {u:.2f} -> dominated by {dom or 'none'}")
        ok2 = out["hypotheses"] and ok_noise
        ok3 = bool((g.sec <= 24 * 3600).all())
        if cmp is not None:
            c = cmp[cmp.slab == sl]                                     # 18 of 20 = 90 % of the problems compared
            ok1 = len(c) > 0 and c.ok.sum() >= 0.9 * len(c)
            print(f"slab {sl} fit vs sec. 50.108: {int(c.ok.sum())} of {len(c)} within 0.02 + 2 SE; diff median "
                  f"{c['diff'].median():+.4f} (new lower in {int((c['diff'] < 0).sum())})")
        else:
            ok1 = None
        print(f"slab {sl}: noise / truth {nr.round(3).to_dict()}; jobs within 24 h {ok3}")
        full = len(g) == 20
        verdict[sl] = (("PASS" if ok1 and ok2 and ok3 else "FAIL") if ok1 is not None else "rule 1 pending") if full \
            else f"incomplete ({len(g)})"
    print("VERDICT", verdict)


# ------------------------------------------------------------------------------------------------ checks
def checks():
    import a2_disjoint as dj
    ok = {}
    probs = (("diabetes", 11, 3, 3), ("preterm", 12, 3, 2), ("diabetes", 13, 4, 3), ("preterm", 14, 4, 4))
    worst_l = worst_s = 0.0
    cover = []
    for ds, seed, gsize, K in probs:
        prob = dj.prep(ds, seed, gsize); p = prob["p"]; ex = prob["ex"]
        lpc = hy.by_code(ex); ex_h, _ = hy.exact_hyp(lpc)
        ref, zs = dj.a2_ref(ds, seed, gsize, K); z = zs[int(ref["lbuild_pick"])]
        for cap in (50, 200):
            keys, _ = al.list_mixture(z, K, p, al.TARGET, cap); L = np.array(list(keys.values()))
            T = af.FTarget(prob["model"]); cl = Climber(T, p)
            # B1 (listed): the exact part alone, normalised over U, against hy.readout
            ro_l, _, U, _ = hy.readout(lpc, hy.codes_of(L), p)
            Ub = cl.exact_part(L)
            sc = np.array([T.score(np.frombuffer(k, np.uint8)) for k in Ub]); w = np.exp(sc - logsumexp(sc))
            mine = {}
            for k, wk in zip(Ub, w):
                c = int(hy.codes_of(np.frombuffer(Ub[k], np.uint8)[None])[0]); mine[c] = mine.get(c, 0.0) + float(wk)
            d_l = max(abs(mine.get(h, 0) - ro_l.get(h, 0)) for h in set(mine) | set(ro_l))
            worst_l = max(worst_l, d_l, 0.0 if len(Ub) == len(U) else 1.0)
            # B1 (stratified): the same draws as a2_sampled.readout_S
            ro_s, _, _ = sa.readout_S(lpc, z, K, p, L, np.random.default_rng(9), N_READ)
            P, SE, _, _ = readout_scaled(T, cl, z, K, p, L, np.random.default_rng(9), N_READ, n_boot=0)
            Pc = {int(hy.codes_of(np.frombuffer(h, np.uint8)[None])[0]): v for h, v in P.items()}
            d_s = max(abs(Pc.get(h, 0) - ro_s.get(h, 0)) for h in set(Pc) | set(ro_s))
            worst_s = max(worst_s, d_s)
            # B3: bootstrap coverage with fresh draws, several replications
            for r in range(10):
                P, SE, _, _ = readout_scaled(T, cl, z, K, p, L, np.random.default_rng((7, r, cap, seed)), N_READ)
                for h, v in P.items():
                    c = int(hy.codes_of(np.frombuffer(h, np.uint8)[None])[0])
                    if ex_h.get(c, 0.0) >= MAJOR:
                        cover.append(abs(v - ex_h[c]) <= 1.96 * SE[h] + 1e-12)
            print(f"  {ds} {seed} g{gsize} K {K} cap {cap}: listed |diff| {d_l:.1e} (|U| {len(Ub)} vs {len(U)}), "
                  f"stratified |diff| {d_s:.1e}", flush=True)
    ok["B1"] = worst_l < 1e-10 and worst_s < 1e-10
    print(f"B1 scaled readout vs a2_hypotheses / a2_sampled on the same sets and draws: largest |diff| listed {worst_l:.1e}, "
          f"stratified {worst_s:.1e} -> {'pass' if ok['B1'] else 'FAIL'}")
    # B2: every set in the exact part -> the exact hypotheses (diabetes 11, 15 features)
    prob = dj.prep("diabetes", 11, 3); p = prob["p"]; ex = prob["ex"]; lpc = hy.by_code(ex); ex_h, _ = hy.exact_hyp(lpc)
    T = af.FTarget(prob["model"]); cl = Climber(T, p)
    ref, zs = dj.a2_ref("diabetes", 11, 3, 3); z = zs[int(ref["lbuild_pick"])]
    P, _, n_off, _ = readout_scaled(T, cl, z, 3, p, ex["masks"], np.random.default_rng(1), N_READ, n_boot=0)
    Pc = {int(hy.codes_of(np.frombuffer(h, np.uint8)[None])[0]): v for h, v in P.items()}
    d = max(abs(Pc.get(h, 0) - ex_h.get(h, 0)) for h in set(Pc) | set(ex_h))
    ok["B2"] = d < 1e-10 and n_off == 0
    print(f"B2 every set exact: largest |diff| {d:.1e}, draws outside {n_off} -> {'pass' if ok['B2'] else 'FAIL'}")
    cv = float(np.mean(cover))
    ok["B3"] = cv >= 0.90
    print(f"B3 bootstrap 95 % intervals cover the exact probability in {cv:.3f} of {len(cover)} (major hypothesis, "
          f"replication) pairs -> {'pass' if ok['B3'] else 'FAIL'} (pass: >= 0.90)")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


B3_PROBS = (("diabetes", 11, 3, 3), ("preterm", 12, 3, 2), ("diabetes", 13, 4, 3), ("preterm", 14, 4, 4))


def defensive_test(out):
    """Sec. 50.125: the stratified readout with draws from q against the defensive mixture q/2 + q_eps/2 (eps 1/p), on
    B3's exact problems; D0 first (the mixture's density sums to one; its estimate converges to the exact hypotheses)."""
    import a2_disjoint as dj
    import pandas as pd
    # D0: density and consistency on diabetes 11 (15 features)
    prob = dj.prep("diabetes", 11, 3); p = prob["p"]; lpc = hy.by_code(prob["ex"]); ex_h, _ = hy.exact_hyp(lpc)
    ref, zs = dj.a2_ref("diabetes", 11, 3, 3); z = zs[int(ref["lbuild_pick"])]
    allG = ((np.arange(2 ** p)[:, None] >> np.arange(p)) & 1).astype(float)
    lam, eps = 0.5, 1.0 / p
    lmix = np.logaddexp(np.log1p(-lam) + sa.log_q_rows(allG, z, 3), np.log(lam) + log_q_flat(allG, z, 3, eps))
    s = float(np.exp(logsumexp(lmix)))
    G = draw_proposal(z, 3, p, 400000, np.random.default_rng(3), (lam, eps))[0]
    freq = np.bincount(hy.codes_of(G), minlength=2 ** p) / len(G)
    tv = 0.5 * float(np.abs(freq - np.exp(lmix)).sum())
    # tolerance changed after the first run (TV < 0.02 failed at 0.0231): sampling noise alone gives TV of that size over
    # 32,768 sets, so the draws are tested by chi-square goodness of fit (sets expected < 5 times pooled) and the TV of
    # 400,000 exact draws from the density is printed as the noise level
    from scipy.stats import chisquare
    e = np.exp(lmix) * len(G); o = freq * len(G); big = e >= 5
    pv = float(chisquare(np.append(o[big], o[~big].sum()), np.append(e[big], e[~big].sum())).pvalue)
    ref_freq = np.bincount(np.random.default_rng(5).choice(2 ** p, len(G), p=np.exp(lmix) / np.exp(lmix).sum()),
                           minlength=2 ** p) / len(G)
    tv_ref = 0.5 * float(np.abs(ref_freq - np.exp(lmix)).sum())
    keys, _ = al.list_mixture(z, 3, p, al.TARGET, 50); L = np.array(list(keys.values()))
    T = af.FTarget(prob["model"]); cl = Climber(T, p)
    P, _, _, _ = readout_scaled(T, cl, z, 3, p, L, np.random.default_rng(4), 200000, n_boot=0, defensive=(lam, eps))
    Pc = {int(hy.codes_of(np.frombuffer(h, np.uint8)[None])[0]): v for h, v in P.items()}
    d0 = hy.change(Pc, ex_h)
    ok0 = abs(s - 1) < 1e-10 and pv >= 1e-3 and d0 < 0.01
    print(f"D0 mixture density sums to {s:.12f}; draws vs density: chi-square p {pv:.3f} ({int(big.sum())} bins + pooled), "
          f"TV {tv:.4f} (exact draws from the density: {tv_ref:.4f}); readout with 200,000 draws vs exact {d0:.4f} -> "
          f"{'pass' if ok0 else 'FAIL'} (sum 1, chi-square p >= 0.001, change < 0.01)", flush=True)
    if not ok0:
        return
    arms = (("q", None, N_READ), ("mix", "mix", N_READ), ("mix4000", "mix", 4 * N_READ))
    trials(out, arms, slack=1e-12, decide="mix")


def trials(out, arms, slack, decide):
    """The 80 readouts (B3's 4 problems x caps 50 / 200 x 10 replications) for each arm (name, kind, draws); kind None =
    q, "mix" = sec. 50.125's defensive mixture, "amis" = sec. 50.127. A major hypothesis is covered when its error is at
    most 1.96 SE + slack (sec. 50.125: 1e-12; sec. 50.127: 1e-4)."""
    import a2_disjoint as dj
    import pandas as pd
    rows = []
    for ds, seed, gsize, K in B3_PROBS:
        prob = dj.prep(ds, seed, gsize); p = prob["p"]; lpc = hy.by_code(prob["ex"]); ex_h, _ = hy.exact_hyp(lpc)
        ref, zs = dj.a2_ref(ds, seed, gsize, K); z = zs[int(ref["lbuild_pick"])]
        T = af.FTarget(prob["model"])
        for cap in (50, 200):
            keys, _ = al.list_mixture(z, K, p, al.TARGET, cap); L = np.array(list(keys.values()))
            cl = Climber(T, p)
            for arm, kind, N in arms:
                for r in range(10):
                    if kind is None:
                        sd, kw = (7, r, cap, seed), {}
                    elif kind == "mix":
                        sd, kw = (7, r, cap, seed, N), dict(defensive=(0.5, 1.0 / p))
                    else:
                        sd, kw = (7, r, cap, seed, N, 2), dict(amis=5)
                    dg = {}
                    P, SE, n_off, nU = readout_scaled(T, cl, z, K, p, L, np.random.default_rng(sd), N, diag=dg, **kw)
                    Pc = {int(hy.codes_of(np.frombuffer(h, np.uint8)[None])[0]): (v, SE[h]) for h, v in P.items()}
                    cov = [abs(Pc.get(h, (0.0, 0.0))[0] - v) <= 1.96 * Pc.get(h, (0.0, 0.0))[1] + slack
                           for h, v in ex_h.items() if v >= MAJOR]
                    err = hy.change({h: v for h, (v, _) in Pc.items()}, ex_h)
                    rows.append(dict(dataset=ds, seed=seed, K=K, p=p, cap=cap, arm=arm, N=N, rep=r, n_off=n_off,
                                     U=nU, change=err, ok=int(err <= TOL), n_cov=len(cov), covered=sum(cov),
                                     ess=dg["ess"], wmax=dg["wmax"]))
            g = pd.DataFrame(rows); g = g[(g.dataset == ds) & (g.seed == seed) & (g.cap == cap)]
            print(f"  {ds} {seed} K {K} cap {cap}: " + "; ".join(
                f"{a}: within 0.02 {int(h.ok.sum())}/10, change median {h.change.median():.3f} max {h.change.max():.3f}, "
                f"coverage {h.covered.sum() / max(h.n_cov.sum(), 1):.2f}, ESS {h.ess.median():.2f}"
                for a, h in g.groupby("arm", sort=False)), flush=True)
    d = pd.DataFrame(rows); d.to_csv(out, index=False)
    print("\narm      within 0.02     coverage   change median / q90 / max   ESS median   largest weight median")
    verdict = {}
    for a, h in d.groupby("arm", sort=False):
        cv = h.covered.sum() / h.n_cov.sum(); acc = h.ok.mean()
        print(f"{a:8s} {int(h.ok.sum()):3d}/{len(h)} ({acc:.2f})   {cv:.3f}      {h.change.median():.3f} / "
              f"{h.change.quantile(0.9):.3f} / {h.change.max():.3f}         {h.ess.median():.3f}        {h.wmax.median():.3f}")
        verdict[a] = "PASS" if cv >= 0.90 and acc >= 0.90 else "FAIL"
    print("per problem, within 0.02 (of 20):")
    print(d.groupby(["arm", "dataset", "seed"], sort=False).ok.sum().unstack([1, 2]).to_string())
    print(f"VERDICT ({decide} decides; the others are anchors or reported)", verdict)


def amis_test(out):
    """Sec. 50.127. A0 first (diabetes 11, 15 features): every proposal's density sums to one; the AMIS readout with
    100,000 draws is within 0.01 of exact."""
    import a2_disjoint as dj
    prob = dj.prep("diabetes", 11, 3); p = prob["p"]; lpc = hy.by_code(prob["ex"]); ex_h, _ = hy.exact_hyp(lpc)
    ref, zs = dj.a2_ref("diabetes", 11, 3, 3); z = zs[int(ref["lbuild_pick"])]
    keys, _ = al.list_mixture(z, 3, p, al.TARGET, 50); L = np.array(list(keys.values()))
    T = af.FTarget(prob["model"]); cl = Climber(T, p)
    info = {}
    amis_draws(T, cl.exact_part(L), z, 3, p, 4000, np.random.default_rng(6), info=info)
    allG = ((np.arange(2 ** p)[:, None] >> np.arange(p)) & 1).astype(float)
    sums = [float(np.exp(logsumexp(bmix_logpdf(allG, *pr)))) for pr in info["props"]]
    P, _, _, _ = readout_scaled(T, cl, z, 3, p, L, np.random.default_rng(4), 100000, n_boot=0, amis=5)
    Pc = {int(hy.codes_of(np.frombuffer(h, np.uint8)[None])[0]): v for h, v in P.items()}
    d0 = hy.change(Pc, ex_h)
    ok0 = max(abs(x - 1) for x in sums) < 1e-10 and d0 < 0.01
    print(f"A0 proposal densities sum to {', '.join(f'{x:.12f}' for x in sums)}; AMIS readout with 100,000 draws vs exact "
          f"{d0:.4f} -> {'pass' if ok0 else 'FAIL'} (sums 1, change < 0.01)", flush=True)
    if not ok0:
        return
    arms = (("q", None, N_READ), ("mix", "mix", N_READ), ("mix4000", "mix", 4 * N_READ),
            ("amis", "amis", N_READ), ("amis4000", "amis", 4 * N_READ))
    trials(out, arms, slack=1e-4, decide="amis")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--defensive-test", dest="defensive_test")
    ap.add_argument("--amis-test", dest="amis_test")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--analyze")
    ap.add_argument("--compare-csv", dest="compare_csv")
    ap.add_argument("--dataset", choices=["diabetes", "preterm"])
    ap.add_argument("--reps", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--slab", choices=["noise", "one"])
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--n-each", dest="n_each", type=int, default=5)
    ap.add_argument("--no-path", dest="path_rule", action="store_false")
    ap.add_argument("--out")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.check:
        return checks()
    if a.defensive_test:
        return defensive_test(a.defensive_test)
    if a.amis_test:
        return amis_test(a.amis_test)
    if a.compare:
        return compare(*a.compare, a.out)
    if a.analyze:
        return analyze(a.analyze, a.compare_csv)
    rows, recs = [], {}
    if a.resume and os.path.exists(a.out):
        rows = list(csv.DictReader(open(a.out)))
        if os.path.exists(a.out[:-4] + ".json"):
            recs = json.load(open(a.out[:-4] + ".json"))
    done = {int(r["rep"]) for r in rows}
    for rep in a.reps:
        if rep in done:
            print(f"rep {rep}: already done", flush=True); continue
        row, rec = run(a.dataset, rep, a.K, a.slab, a.n_each, path_rule=a.path_rule)
        rows.append(row); recs[str(rep)] = rec
        print(f"{a.dataset} rep {rep} {a.slab} K {a.K}: hypotheses found {row['found_h']} union {row['union_h']} major "
              f"{row['n_major']} (live components: found {row['found']} union {row['union']} live {row['live']}) | "
              f"noise/truth {row['noise_ratio_q']:.2f} | estimate {row['F_eval']:.4f} +- {row['F_eval_se']:.4f} | "
              f"K path stop {row['kstop_path']} | fit {row['sec_fit']:.0f}s readout {row['sec_readout']:.0f}s", flush=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval=""); w.writeheader(); w.writerows(rows)
        with open(a.out[:-4] + ".json", "w") as f:
            json.dump(recs, f)


if __name__ == "__main__":
    main()
