"""Plan sec. 50.103: Mai et al.'s three modelling choices (their sec. 2.1) as a 2 x 2 x 2 factorial on the exact problems
of sec. 50.98. Each combination changes only the target p(set | y); fitting, listing and build-up are those of
a2_listed.py (lbuild) and a2_exact.py (brepw, post: the exact reference), unchanged.

Factors (first level = ours so far, second = Mai et al.):
  noise  given  the true noise sd sigma (a2_exact.design)
         int    integrated out, prior 1 / sigma^2, intercept integrated with a flat prior (y is centred: n -> n - 1)
  slab   one    beta_j ~ N(0, 1) in units of sd(y)
         noise  beta_j ~ N(0, sigma^2)
  rate   fixed  inclusion rate 5 / p
         int    integrated out, Beta(a, 1) with a = 5 / (p - 5) (prior expected size 5): beta-binomial prior on sets
log p(y | set) up to a constant shared by all sets (s = size, X_S its columns, G = X'X, h = X'y, nu = n - 1):
  given, one    log N(y; 0, sigma^2 I + X_S X_S')                       = em.exact_posterior (the current score)
  given, noise  log N(y; 0, sigma^2 (I + X_S X_S'))                     the same with tau = sigma
  int, noise    -1/2 log|I + G_SS| - nu/2 log(y'y - h_S'(I + G_SS)^-1 h_S)   (Mai et al.)
  int, one      log of the integral over t = log sigma^2 of
                f(t) = -(nu - s)/2 t - 1/2 sum_i log(e^t + l_i) - 1/2 e^-t (y'y - sum_i c_i^2 / (e^t + l_i)),
                l_i, V = eigenvalues, eigenvectors of G_SS, c = V'h_S; trapezoid rule on a fixed grid in t
                (step <= a quarter of the posterior sd of t, sqrt(2 / nu)); grid edges checked.
Also per set: E[sigma^2 | set, y] (given: sigma^2; Mai: R / (nu - 2); int, one: from the same grid), so the enumeration
reports the posterior mean of the noise variance.
The current combination (given, one, fixed) is run through the unchanged code paths (em.exact_posterior, a2_listed.Target)
so that it reproduces sec. 50.102; its exact reference is that of sec. 50.99 (not rerun).
Sec. 50.107 adds the prior expected size m as a fourth element of a combination (default 5, the truth): fixed rate
        m / p, integrated rate Beta(a, 1) with a = m / (p - m). Names: int-noise-int-m2 etc.; a 3-part name means m = 5.
Usage   a2_factorial.py --check
        a2_factorial.py --dataset diabetes --seeds 11 --K 3 --group-size 4 --noise int --out x.csv
        a2_factorial.py ... --combos int-one-fixed given-noise-int [--resume]
"""
import argparse, csv, json, os, sys, time
from itertools import product
import numpy as np
from scipy.special import betaln, gammaln, logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2_exact as ax                                       # noqa: E402
import a2_listed as al                                      # noqa: E402

em, TAU = ax.em, ax.TAU
BASE = ("given", "one", "fixed")
COMBOS = [(a, b, c) for a in ("given", "int") for b in ("one", "noise") for c in ("fixed", "int")]
T_LO, T_HI = -12.0, 3.0                                     # grid in t = log sigma^2 (y has sd 1)


def name(c):
    return "-".join(c[:3]) + (f"-m{c[3]:g}" if len(c) > 3 else "")


def parse(s):
    """'int-noise-int' -> 3-tuple (m = 5); 'int-noise-int-m2' -> (int, noise, int, 2.0)."""
    q = s.split("-")
    return tuple(q[:3]) + ((float(q[3][1:]),) if len(q) > 3 else ())


def log_prior(s, p, rate, m=5):
    s = np.asarray(s, float)
    if rate == "fixed":
        om = m / p
        return s * np.log(om) + (p - s) * np.log1p(-om)
    a = m / (p - m)
    return betaln(a + s, 1 + p - s) - betaln(a, 1)


class Model:
    """One combination: lik(idx) = (log p(y | set) up to a shared constant, E[sigma^2 | set, y]); prior(s)."""
    def __init__(self, Xs, y, sigma, noise, slab, rate, m=5):
        X = np.asarray(Xs, float); y = np.asarray(y, float)
        self.n, self.p = X.shape; self.m = m
        self.noise, self.slab, self.rate, self.sigma = noise, slab, rate, float(sigma)
        self.G = X.T @ X; self.h = X.T @ y; self.yy = float(y @ y); self.nu = self.n - 1
        dt = min(0.025, 0.25 * np.sqrt(2 / self.nu))
        self.t = np.arange(T_LO, T_HI + dt / 2, dt); self.et = np.exp(self.t); self.dt = dt
        self.edge = 0                                       # sets whose integrand is not negligible at a grid edge

    def prior(self, s):
        return log_prior(s, self.p, self.rate, self.m)

    def lik(self, idx):
        s = len(idx)
        if self.noise == "given":
            sg = self.sigma; tau = 1.0 if self.slab == "one" else sg
            lz = -0.5 * self.yy / sg ** 2
            if s:
                Lc = np.linalg.cholesky(self.G[np.ix_(idx, idx)] / sg ** 2 + np.eye(s) / tau ** 2)
                u = np.linalg.solve(Lc, self.h[idx] / sg ** 2)
                lz += -np.log(np.diag(Lc)).sum() - s * np.log(tau) + 0.5 * u @ u
            return float(lz), sg ** 2
        if self.slab == "noise":
            ld, R = 0.0, self.yy
            if s:
                Lc = np.linalg.cholesky(self.G[np.ix_(idx, idx)] + np.eye(s))
                u = np.linalg.solve(Lc, self.h[idx])
                ld, R = np.log(np.diag(Lc)).sum(), self.yy - u @ u
            return float(-ld - 0.5 * self.nu * np.log(R)), float(R / (self.nu - 2))
        return self.quad(idx, tied=False)

    def quad(self, idx, tied=False):
        """log of the integral over t of the marginal with the slab variance 1 (tied: sigma^2); E[sigma^2 | set, y]."""
        s = len(idx); t, et = self.t, self.et
        tau2 = et if tied else np.ones_like(et)
        if s:
            lam, V = np.linalg.eigh(self.G[np.ix_(idx, idx)])
            lam = np.maximum(lam, 0.0); c2 = (V.T @ self.h[idx]) ** 2
            D = et[:, None] + tau2[:, None] * lam[None]
            logdet = np.log(D).sum(1); quadf = (tau2[:, None] * c2[None] / D).sum(1)
        else:
            logdet = quadf = 0.0
        f = -0.5 * (self.nu - s) * t - 0.5 * logdet - 0.5 * (self.yy - quadf) / et
        m = f.max()
        if max(f[0], f[-1]) > m - 40:
            self.edge += 1
        w = np.exp(f - m)
        return float(m + np.log(np.trapezoid(w, dx=self.dt))), float((w @ et) / w.sum())


def enumerate_lik(model):
    """log p(y | set) and E[sigma^2 | set, y] on all 2^p sets, in the order of em.exact_posterior."""
    masks = np.array(list(product([0, 1], repeat=model.p)), int)
    ll = np.empty(len(masks)); v = np.empty(len(masks))
    for i, mk in enumerate(masks):
        ll[i], v[i] = model.lik(np.flatnonzero(mk))
    return masks, ll, v


def exact(masks, ll, v, p, rate, m=5):
    lm = ll + log_prior(masks.sum(1), p, rate, m)
    logZ = float(logsumexp(lm)); lp = lm - logZ; pr = np.exp(lp)
    return dict(logZ=logZ, logprob=lp, masks=masks, pip=pr @ masks, noise_var=float(pr @ v))


class FTarget(al.Target):
    """a2_listed.Target with the score of one combination (same cache and log Z^)."""
    def __init__(self, model):
        self.model, self.p, self.cache = model, model.p, {}

    def score(self, g):
        k = al.key(g); val = self.cache.get(k)
        if val is None:
            idx = np.flatnonzero(g)
            val = float(self.model.lik(idx)[0] + self.model.prior(len(idx)))
            self.cache[k] = val
        return val


def sets_of(comps):
    """The live sets of a comps string, without weights and order (starts that tie exactly may list the same mixture
    with its components in another order; which tied start is picked can differ between machines)."""
    return sorted(c.split(":")[1] for c in str(comps).split(";") if c)


def found(comps, planted):
    """Planted effects in the union of the live components (comps string of support_readout) and the union size."""
    sets = [set(map(int, c.split(":")[1].split("-"))) if c.split(":")[1] else set() for c in str(comps).split(";") if c]
    u = set().union(*sets) if sets else set()
    return len(u & set(planted)), len(u)


def run_factorial(dataset, seed, K, gsize, combos, n_each=5, start_size=None, lbuild_only=False):
    """All combinations on one problem: per combination the enumeration, lbuild, and (not for BASE) brepw and post.
    Sec. 50.108: start_size = lbuild's search start (a2_listed.start_set); lbuild_only skips buildw, brepw and post (the
    reference fits come from an earlier run)."""
    pub = dataset in ax.PUBLIC
    Xs, y, sigma, G, cols, rmax = ax.design(dataset, 0 if pub else seed, 1 if pub else gsize)
    p = Xs.shape[1]; planted = [] if pub else [g[0] for g in G]
    liks, rows, recs = {}, [], {}
    for c in combos:
        noise, slab, rate = c[:3]; msz = c[3] if len(c) > 3 else 5
        t0 = time.perf_counter()
        if c == BASE:
            ex = em.exact_posterior(Xs, y, sigma, TAU, 5 / p); ex["noise_var"] = sigma ** 2; target = None; edge = 0
        else:
            m = Model(Xs, y, sigma, noise, slab, rate, msz)
            if (noise, slab) not in liks:
                liks[(noise, slab)] = (*enumerate_lik(m), m.edge)
            masks, ll, v, edge = liks[(noise, slab)]
            ex = exact(masks, ll, v, p, rate, msz)
            target = (lambda m=m: FTarget(m))
        pex = np.exp(ex["logprob"]); top = int(np.argmax(pex))
        row = dict(dataset=dataset, seed=seed, K=K, p=p, gsize=gsize, combo=name(c), noise=noise, slab=slab, rate=rate, m_prior=msz,
                   n=len(y), sigma_true=float(sigma), noise_sd_post=float(np.sqrt(ex["noise_var"])), grid_edge=edge,
                   planted="-".join(map(str, planted)),
                   pip_planted=float(np.mean(ex["pip"][planted])) if planted else np.nan,
                   top_set="-".join(map(str, np.flatnonzero(ex["masks"][top]))), top_prob=float(pex[top]),
                   exact_size=float(pex @ ex["masks"].sum(1)), exact_sec=round(time.perf_counter() - t0, 1),
                   start_size=-1 if start_size is None else start_size)
        r, rc = al.run_listed(dataset, seed, K, gsize, n_each=n_each, arms=("lbuild",), ex=ex, target=target,
                              start_size=start_size)
        row.update(r); recs[name(c)] = dict(lbuild=rc["lbuild"])
        arms = ["lbuild"]
        if c != BASE and not lbuild_only:
            r2, rc2 = ax.run_fw(dataset, seed, K, gsize, n_each=n_each, only=("brepw", "post"), ex=ex)
            row.update({k: v for k, v in r2.items() if k.split("_")[0] in ("brepw", "buildw", "post")})
            recs[name(c)].update(rc2); arms += ["buildw", "brepw", "post"]
        for a in arms:
            if planted:
                row[f"{a}_found"], row[f"{a}_union"] = found(row[f"{a}_comps"], planted)
            else:
                row[f"{a}_union"] = found(row[f"{a}_comps"], [])[1]
        row["sec"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        print(f"{dataset} seed {seed} K {K} p {p} {name(c)}: noise sd post {row['noise_sd_post']:.3f} (true {sigma:.3f}), "
              f"planted pip {row['pip_planted']:.3f}, top {row['top_set']} {row['top_prob']:.3f} | "
              + " | ".join(f"{a} {row[a + '_kl']:.4f}" for a in arms) + f" | {row['sec']:.0f}s", flush=True)
    return rows, recs


# ------------------------------------------------------------------------------------------------ checks
def dense_score(X, y, sigma, idx, noise, slab, c=1e4):
    """log p(y | set) by direct n x n computation (up to the constant of the combination): given noise = the Gaussian
    density; integrated noise = numerical integral over t = log sigma^2 (scipy quad), intercept as a column of ones with
    prior variance c (y centred, so this removes one factor of sigma exactly as c grows)."""
    from scipy.integrate import quad
    n = len(y); XS = X[:, idx]; one = np.ones((n, 1))
    def logn(t):
        s2 = np.exp(t); tau2 = 1.0 if slab == "one" else s2
        S = s2 * np.eye(n) + tau2 * XS @ XS.T
        if noise == "int":
            S = S + c * one @ one.T
        sd, ld = np.linalg.slogdet(S)
        return -0.5 * ld - 0.5 * y @ np.linalg.solve(S, y)
    if noise == "given":
        return float(logn(np.log(sigma ** 2)))
    tt = np.linspace(T_LO, T_HI, 301); ff = np.array([logn(t) for t in tt]); m = ff.max(); tm = tt[np.argmax(ff)]
    val = quad(lambda t: np.exp(logn(t) - m), T_LO, T_HI, points=[tm], limit=200, epsabs=0, epsrel=1e-11)[0]
    return float(m + np.log(val))


def checks():
    """F1 Model(given, one, fixed) enumeration = em.exact_posterior.
    F2 every score against the direct n x n computation on random sets (differences to the empty set).
    F3 quadrature with the slab tied to the noise = Mai et al.'s closed form (+ the known constant).
    F4 integrated rate: prior sums to 1 over all sets, expected size 5 (both rates), at 15 and 20 features.
    F5 FTarget scores = the enumeration for every new combination; grid edges never reached.
    F6 the current combination through run_factorial reproduces the sec. 50.102 row (diabetes seed 11, K 2, 15 features):
       KL values within 1e-6, the KL of every start and the live sets identical."""
    ok = {}
    Xs, y, sigma, G, cols, rmax = ax.design("diabetes", 11, 3)
    p = Xs.shape[1]; rng = np.random.default_rng(5)
    m0 = Model(Xs, y, sigma, *BASE)
    masks, ll, v = enumerate_lik(m0)
    e1 = exact(masks, ll, v, p, "fixed"); e0 = em.exact_posterior(Xs, y, sigma, TAU, 5 / p)
    d = float(np.max(np.abs(e1["logprob"] - e0["logprob"])))
    ok["F1"] = d < 1e-10
    print(f"F1 current combination vs em.exact_posterior: max |diff log p| {d:.1e} -> {'pass' if ok['F1'] else 'FAIL'}")
    sets = [np.array([], int)] + [np.sort(rng.choice(p, k, replace=False)) for k in (1, 2, 3, 5, 8, 12)]
    worst = 0.0
    for noise, slab in product(("given", "int"), ("one", "noise")):
        m = Model(Xs, y, sigma, noise, slab, "fixed")
        a = np.array([m.lik(i)[0] for i in sets]); b = np.array([dense_score(Xs, y, sigma, i, noise, slab) for i in sets])
        dd = float(np.max(np.abs((a - a[0]) - (b - b[0])))); worst = max(worst, dd)
        print(f"   {noise}-{slab}: max |diff| of score differences {dd:.1e}")
    ok["F2"] = worst < 1e-6
    print(f"F2 scores vs direct n x n computation: worst {worst:.1e} -> {'pass' if ok['F2'] else 'FAIL'}")
    mm = Model(Xs, y, sigma, "int", "noise", "fixed")
    const = gammaln(mm.nu / 2) + mm.nu / 2 * np.log(2)
    rs = [np.sort(rng.choice(p, int(rng.integers(0, p + 1)), replace=False)) for _ in range(50)]
    d = max(abs(mm.quad(i, tied=True)[0] - const - mm.lik(i)[0]) for i in rs)
    dv = max(abs(mm.quad(i, tied=True)[1] - mm.lik(i)[1]) / mm.lik(i)[1] for i in rs)
    ok["F3"] = d < 1e-8 and dv < 1e-8
    print(f"F3 quadrature (slab tied) vs Mai et al. closed form: max |diff| {d:.1e}, noise variance rel {dv:.1e} "
          f"-> {'pass' if ok['F3'] else 'FAIL'}")
    from scipy.special import comb
    worst = 0.0
    for q in (15, 20):
        s = np.arange(q + 1); cnt = comb(q, s)
        for rate in ("fixed", "int"):
            pr = cnt * np.exp(log_prior(s, q, rate))
            worst = max(worst, abs(pr.sum() - 1), abs(pr @ s - 5))
    ok["F4"] = worst < 1e-10
    print(f"F4 rate priors: sum 1 and expected size 5 at 15 and 20 features, worst {worst:.1e} -> {'pass' if ok['F4'] else 'FAIL'}")
    worst, edges = 0.0, 0
    for c in COMBOS[1:]:
        m = Model(Xs, y, sigma, *c); T = FTarget(m)
        mk, l2, v2 = enumerate_lik(m); edges += m.edge
        ex = exact(mk, l2, v2, p, c[2])
        sc = np.array([T.score(g) for g in mk])
        worst = max(worst, float(np.max(np.abs(sc - ex["logZ"] - ex["logprob"]))), abs(T.logZ() - ex["logZ"]))
    ok["F5"] = worst < 1e-9 and edges == 0
    print(f"F5 listed scores vs enumeration, all new combinations: {worst:.1e}; sets reaching a grid edge {edges} "
          f"-> {'pass' if ok['F5'] else 'FAIL'}")
    ref = os.path.expanduser("~/Github/Kat-er-ina/gemss_testing/algorithm_comparison/results/amvi/a2_listed/A2L_g3_K2_diabetes.csv")
    if os.path.exists(ref):
        old = next(r for r in csv.DictReader(open(ref)) if int(r["seed"]) == 11)
        rows, _ = run_factorial("diabetes", 11, 2, 3, [BASE])
        new = rows[0]
        d = max(abs(float(old[k]) - float(new[k])) for k in ("lbuild_kl", "lbuild_F_listed", "lbuild_kl_bestexact"))
        same = (old["lbuild_kl_starts"] == new["lbuild_kl_starts"]
                and sets_of(old["lbuild_comps"]) == sets_of(new["lbuild_comps"]))
        ok["F6"] = d < 1e-6 and same
        print(f"F6 current combination reproduces sec. 50.102 (diabetes 11, K 2): max |diff| {d:.1e}, KL of every start "
              f"and the live sets identical {same} -> {'pass' if ok['F6'] else 'FAIL'}")
    else:
        print("F6 skipped: sec. 50.102 results not found")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


def checks_m():
    """Sec. 50.107. M1 the rate priors sum to 1 with expected size m (m 2, 5, 10; 15 and 20 features; fixed and
    integrated). M2 a 4-part combination with m = 5 gives the 3-part combination's exact posterior to the last bit, and
    run_factorial reproduces its sec. 50.103 row for diabetes seed 11, K 2, 15 features (int-noise-int): KL of every start
    and live sets identical. M3 the enumeration is shared between m values (one enumeration per noise and slab)."""
    from scipy.special import comb
    worst = 0.0
    for q in (15, 20):
        s = np.arange(q + 1); cnt = comb(q, s)
        for rate in ("fixed", "int"):
            for mm in (2, 5, 10):
                pr = cnt * np.exp(log_prior(s, q, rate, mm))
                worst = max(worst, abs(pr.sum() - 1), abs(pr @ s - mm))
    print(f"M1 rate priors sum 1, expected size m: worst {worst:.1e} -> {'pass' if worst < 1e-10 else 'FAIL'}")
    Xs, y, sigma, G, cols, rmax = ax.design("diabetes", 11, 3); p = Xs.shape[1]
    md = Model(Xs, y, sigma, "int", "noise", "int"); mk, ll, v = enumerate_lik(md)
    e3 = exact(mk, ll, v, p, "int"); e4 = exact(mk, ll, v, p, "int", 5.0)
    d = float(np.max(np.abs(e3["logprob"] - e4["logprob"])))
    ref = os.path.expanduser("~/Github/Kat-er-ina/gemss_testing/algorithm_comparison/results/amvi/a2_factorial/A2X_g3_K2_diabetes_int.csv")
    old = next(r for r in csv.DictReader(open(ref)) if int(r["seed"]) == 11 and r["combo"] == "int-noise-int")
    t0 = time.perf_counter()
    rows, _ = run_factorial("diabetes", 11, 2, 3, [("int", "noise", "int", 5.0), ("int", "noise", "int", 2.0)])
    new = rows[0]
    same = (old["lbuild_kl_starts"] == new["lbuild_kl_starts"] and sets_of(old["lbuild_comps"]) == sets_of(new["lbuild_comps"])
            and abs(float(old["brepw_kl"]) - new["brepw_kl"]) < 1e-6)
    print(f"M2 m = 5 as 4-part: exact posterior max |diff| {d:.1e}; sec. 50.103 row reproduced {same} "
          f"-> {'pass' if d == 0 and same else 'FAIL'}")
    print(f"M3 m 2 on the same enumeration: expected size {rows[1]['exact_size']:.2f} (m 5: {new['exact_size']:.2f}); "
          f"two combinations in {time.perf_counter() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--check-m", action="store_true", help="sec. 50.107 checks M1-M3")
    ap.add_argument("--dataset", choices=["diabetes", "preterm", *ax.PUBLIC])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(11, 21)))
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--group-size", dest="gsize", type=int, default=3)
    ap.add_argument("--noise", choices=["given", "int"], help="all combinations with this noise level")
    ap.add_argument("--combos", nargs="+", help="e.g. int-one-fixed given-noise-int")
    ap.add_argument("--out")
    ap.add_argument("--resume", action="store_true", help="skip (seed, combination) pairs already in --out")
    ap.add_argument("--start-size", dest="start_size", type=int, help="sec. 50.108: searches start from this many largest entries")
    ap.add_argument("--lbuild-only", dest="lbuild_only", action="store_true", help="sec. 50.108: no reference arms")
    a = ap.parse_args()
    if a.check:
        checks(); return
    if a.check_m:
        checks_m(); return
    combos = [parse(c) for c in a.combos] if a.combos else [c for c in COMBOS if c[0] == a.noise]
    assert all(c[:3] in COMBOS for c in combos), combos
    rows_, trajs = [], {}
    if a.resume and os.path.exists(a.out):                  # a job that hit its time limit: keep what it finished
        rows_ = list(csv.DictReader(open(a.out)))
        if os.path.exists(a.out[:-4] + ".json"):
            trajs = json.load(open(a.out[:-4] + ".json"))
    done = {(int(r["seed"]), r["combo"]) for r in rows_}
    for s in a.seeds:
        for c in combos:                                    # written after every combination (long jobs)
            if (s, name(c)) in done:
                print(f"seed {s} {name(c)}: already done", flush=True); continue
            r, tr = run_factorial(a.dataset, s, a.K, a.gsize, [c], start_size=a.start_size, lbuild_only=a.lbuild_only)
            rows_ += r; trajs.setdefault(str(s), {}).update(tr)
            fields = list(dict.fromkeys(k for row in rows_ for k in row))
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, restval="")
                w.writeheader(); w.writerows(rows_)
            with open(a.out[:-4] + ".json", "w") as f:
                json.dump(trajs, f)


if __name__ == "__main__":
    main()
