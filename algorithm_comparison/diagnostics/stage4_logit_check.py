"""Plan sec. 50.64: GEMSS-pm for classification with the adaptive inclusion rate, against exact references.

Data   X of Li et al.'s p = 10 designs (results/datasets.json, their generator, run from their clone); labels
       y ~ Bernoulli(sigma(X beta)), beta = their five-signal pattern scaled to `strength` (label seed
       (data_seed, 50064, round(10 strength))). n 80, p 10.
Model  logistic; point-mass spike-and-slab, tau = 1; omega ~ Beta(1, 1) with shared mean-field q(omega).
Fits   GEMSS-pm: K = 10, init_screened(30) + component 1 from meanfield_multistart, 300 iterations (S = 256).
       Mean field: K = 1, meanfield_multistart, 200 iterations. Per-component JJ bound with updated xi_k (part B);
       both refitted with xi frozen to the mean-field fit's xi (part A).
Refs   part A: stage4_refs.exact_quad (beta-binomial, the frozen bound); part B: stage4_refs.is_logistic (2,000 draws
       per support).
Rows   per method and part: KL = L(Q) + log Z (s.e.), grouped support TV, PIP error, expected size and the
       reference's; IS diagnostics (log Z s.e., smallest ESS among supports with posterior mass > 1e-3).
Usage  stage4_logit_check.py --cells g1_0.7 ... --strength 1.0 --out x.csv [--reps 0..49]
"""
import argparse, csv, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "wrappers")); sys.path.insert(0, HERE)
import explicit_mix as em                                  # noqa: E402
import stage4_refs as rf                                   # noqa: E402

PRIOR = ("betabin", 1.0, 1.0)


ENGINE = "auto"


def fit(X, y, K, seed, xi_frozen=None, n_iter=300):
    m = em.ExplicitMixture(X, y, K=K, tau=1.0, omega=None, a0=1.0, b0=1.0, seed=seed, lik="logistic",
                           xi_frozen=xi_frozen, engine=ENGINE)
    if K > 1:
        m.init_screened(sweeps=30)
    m.meanfield_multistart(0)
    m.fit(n_iter=n_iter if K > 1 else 200, S=256, coupled=K > 1)
    return m


def summarise(m, ref, B, part, tag, out, logZ):
    if part == "A":
        L, se = m.objective(S=16384)
    else:
        L, se = m.objective_true(S=16384, N=4096)
    bq, _ = m.block_probs(B)
    out.update({f"{part}_{tag}_kl": L + logZ, f"{part}_{tag}_kl_se": se,
                f"{part}_{tag}_tv": 0.5 * float(np.abs(bq - rf.block_from_support(ref, B)).sum()),
                f"{part}_{tag}_pip": float(np.mean(np.abs(m.pip() - ref["pip"]))),
                f"{part}_{tag}_size": float(m.pip().sum()),
                f"{part}_{tag}_nsol": len([s for s in m.solutions() if s[1] >= 0.01])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--strength", type=float, required=True)
    ap.add_argument("--reps", type=int, nargs="+", default=list(range(50)))
    ap.add_argument("--amvi", default=os.path.expanduser("~/Github/Kat-er-ina/adaptive-mixture-spike-slab"))
    ap.add_argument("--engine", default="auto", choices=["auto", "numba", "python"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global ENGINE
    ENGINE = a.engine
    sys.path.insert(0, os.path.join(a.amvi, "src"))
    from amvi.data import make_one_triplet, make_two_triplets
    cfgs = json.load(open(os.path.join(a.amvi, "results", "datasets.json")))
    rows = []
    for cell in a.cells:
        g, rho = cell.split("_"); rho = float(rho)
        for c in cfgs:
            if c["p"] != 10 or c["rho"] != rho or ("groups" in c) != (g == "g2") or c["replicate"] not in a.reps:
                continue
            if g == "g1":
                X, _, beta, _, block = make_one_triplet(c); B = sorted(int(b) for b in block)
            else:
                d = make_two_triplets(c); X, beta = d["x"], d["truth"]; B = sorted(int(b) for b in d["groups"].ravel())
            beta = beta * (a.strength / c["signal"])
            rl = np.random.default_rng([c["data_seed"], 50064, int(round(10 * a.strength))])
            y = (rl.random(len(X)) < 1 / (1 + np.exp(-X @ beta))).astype(float)
            out = dict(id=c["id"], groups=g, rho=rho, rep=c["replicate"], strength=a.strength, ybar=float(y.mean()))
            t0 = time.perf_counter()
            refB = rf.is_logistic(X, y, 1.0, PRIOR, M=2000, seed=c["numerical_seed"])
            out.update(ref_secs=time.perf_counter() - t0, B_logZ_se=refB["logZ_se"],
                       B_min_ess=refB["min_ess_massive"], B_ref_size=refB["size"])
            t0 = time.perf_counter()
            mf = fit(X, y, 1, c["numerical_seed"])
            mix = fit(X, y, 10, c["numerical_seed"])
            out["fit_secs"] = time.perf_counter() - t0
            summarise(mf, refB, B, "B", "mf", out, refB["logZ"])
            summarise(mix, refB, B, "B", "pm", out, refB["logZ"])
            # part A: the bound frozen at the mean-field fit's xi, for both methods
            xi = mf.xi[0].copy()
            lam = em.ExplicitMixture.jj_lam(xi)
            W = 2 * lam; t = (2 * y - 1) / (4 * lam)
            cst = float(np.sum(np.logaddexp(0.0, -xi) + xi / 2 - lam * xi ** 2 - 1 / (16 * lam)))
            refA = rf.exact_quad(X, W, t, cst, 1.0, PRIOR)
            out["A_ref_size"] = refA["size"]
            mfA = fit(X, y, 1, c["numerical_seed"], xi_frozen=xi)
            mixA = fit(X, y, 10, c["numerical_seed"], xi_frozen=xi)
            summarise(mfA, refA, B, "A", "mf", out, refA["logZ"])
            summarise(mixA, refA, B, "A", "pm", out, refA["logZ"])
            rows.append(out)
            print(f"{c['id']} s{a.strength}: B KL pm {out['B_pm_kl']:.3f} mf {out['B_mf_kl']:.3f} | TV pm "
                  f"{out['B_pm_tv']:.3f} mf {out['B_mf_tv']:.3f} | size pm {out['B_pm_size']:.2f} ref "
                  f"{out['B_ref_size']:.2f} | A KL pm {out['A_pm_kl']:.3f} mf {out['A_mf_kl']:.3f} | minESS "
                  f"{out['B_min_ess']:.0f} | {out['ref_secs']:.0f}+{out['fit_secs']:.0f}s", flush=True)
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
