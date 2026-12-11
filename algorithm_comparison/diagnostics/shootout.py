"""Plan sec. 50.53: cheap shootout of the untested options (sec. 50.46) through the battery, with reference
implementations run as they are (not vendored).

Methods
  susie     susieR::susie, L 10, defaults (Gaussian likelihood; on the 0/1 labels for classification, as sec. 41).
            Solution = one feature per credible set (susie_get_cs, defaults): count = number of credible sets; union =
            all credible-set members (the candidate features of the alternatives); max |coef| = susie's coefficients.
  sparsevb  sparsevb::svb.fit (Ray, Szabo & Clara; CRAN, GPL-3), family logistic / linear, Laplace slab, defaults
            (intercept FALSE, X standardised). One solution: features with inclusion probability gamma > 0.5. Linear:
            the noise s.d. from svb.fit's own default estimator (selectiveInference::estimateSigma), computed on the
            de-duplicated X because that estimator refuses duplicate columns.
  amvi      Li et al. (2026) adaptive mixture VI, their package run from its repository (no licence: run, never
            vendor), regression only, tau 1, omega D / p, sigma 1 ('parity': GEMSS's sigma = sd(y)) or the true noise
            s.d. sqrt(1/5) on the standardised y ('oracle'). Per component: features with inclusion probability >= 0.5.
  l0        hard-concrete L0 gates (Louizos et al. 2018; beta 2/3, gamma -0.1, zeta 1.1), our minimal implementation:
            Bernoulli or Gaussian (sigma 1) likelihood + log(p/D - 1) per expected open gate (the prior log-odds of
            theta = D/p) + w^2 / 2 (slab s.d. 1), Adam lr 0.05, 3000 full-batch steps, 12 restarts. Per restart:
            features whose deterministic gate min(1, max(0, sigmoid(log a)(zeta - gamma) + gamma)) is > 0.
  gemsspm   sec. 50.68: GEMSS-pm (src/wrappers/explicit_mix.py), K components (12; 1 descriptive), slab s.d. tau,
            adaptive rate omega ~ Beta(1, 1) with shared q(omega), no intercept; logistic via the per-component JJ bound
            (updated xi), Gaussian with sigma 1 ('parity') or sqrt(1/5) ('oracle'). Start: init_screened(30) + component 1
            from meanfield_multistart (sec. 50.63); fit 300 iterations, S 256. Solution k = {j : alpha_kj >= 0.5}, all K
            components; max |coef| = max |mu_kj| over selected (k, j) (stricter than amvi's |alpha mu|). Descriptive:
            the readout over components with weight >= 0.01 (n_comp_w01, share2_w01, union_w01, found_w01).
            Sec. 50.70: --pm-sigma learn (shared mean-field q(sigma^-2), explicit_mix learn_noise=True, start sigma 1)
            or lasso (sigma fixed at the CV-lasso estimate RSS / (n - df), LassoCV 5 folds, random_state seed, as
            sec. 50.10); sigma_hat and the true sigma (1 / sd of the raw semireg y) recorded.
            Sec. 50.77: --pm-dup lambda (penalty on identical supports, explicit_mix dup_penalty; prior suffix
            _dup<lambda>); copies_w01, distinct_w01 and the final collision probability recorded.
Data: core_padding's labels (real / semi / semireg) on the standardised X of diabetes or preterm.
Rows: the battery columns of core_padding count (per-solution counts, union, planted found with near-duplicates
|r| >= 0.9, max |coef|, padding 0 by construction).
Usage: shootout.py --method susie|sparsevb|amvi|l0|gemsspm --dataset diabetes --labels real|semi|semireg --seeds ... --out x.csv
       [--amvi-sigma parity|oracle] [--amvi-src DIR] [--rscript Rscript] [--pm-K 12 --pm-tau 1 --pm-sigma parity|oracle]
"""
import argparse, math, os, subprocess, sys, tempfile, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for q in (ROOT, HERE, os.path.join(ROOT, "scripts")):
    sys.path.insert(0, q)
import core_padding as cp                                   # noqa: E402

D, K_L0 = 10, 12

R_SUSIE = r"""
a <- commandArgs(TRUE); X <- as.matrix(read.csv(a[1], header = FALSE)); y <- scan(a[2], quiet = TRUE)
suppressMessages(library(susieR)); f <- susie(X, y, L = 10)
cs <- susie_get_cs(f, X = X)$cs
writeLines(format(coef(f)[-1], digits = 10), file.path(a[3], "coef.txt"))
writeLines(if (length(cs)) sapply(cs, function(v) paste(v, collapse = " ")) else character(0), file.path(a[3], "cs.txt"))
"""
R_SPARSEVB = r"""
a <- commandArgs(TRUE); X <- as.matrix(read.csv(a[1], header = FALSE)); y <- scan(a[2], quiet = TRUE)
suppressMessages(library(sparsevb)); set.seed(as.integer(a[5]))
if (a[4] == "linear") {   # svb.fit's default noise estimate (selectiveInference::estimateSigma) refuses duplicate
  Xu <- X[, !duplicated(t(X)), drop = FALSE]   # columns (diabetes has 32): same estimator on the de-duplicated X
  s <- selectiveInference::estimateSigma(Xu, y)$sigmahat
  f <- svb.fit(X, y, family = a[4], slab = "laplace", noise_sd = s)
  writeLines(format(s, digits = 10), file.path(a[3], "sigma.txt"))
} else f <- svb.fit(X, y, family = a[4], slab = "laplace")
writeLines(format(f$mu, digits = 10), file.path(a[3], "mu.txt"))
writeLines(format(f$gamma, digits = 10), file.path(a[3], "gamma.txt"))
"""


def run_r(script, X, y, extra, rscript):
    with tempfile.TemporaryDirectory() as td:
        np.savetxt(os.path.join(td, "X.csv"), X, delimiter=",", fmt="%.10g")
        np.savetxt(os.path.join(td, "y.txt"), y, fmt="%.10g")
        sp = os.path.join(td, "run.R")
        open(sp, "w").write(script)
        r = subprocess.run([rscript, sp, os.path.join(td, "X.csv"), os.path.join(td, "y.txt"), td] + extra,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        out = {}
        for f in os.listdir(td):
            if f.endswith(".txt") and f != "y.txt":
                out[f[:-4]] = open(os.path.join(td, f)).read().split("\n")
        return out


def fit_susie(X, y, task, seed, a):
    out = run_r(R_SUSIE, X, y, [], a.rscript)
    coef = np.array([float(v) for v in out["coef"] if v.strip()])
    css = [[int(v) - 1 for v in line.split()] for line in out.get("cs", []) if line.strip()]
    sol_sets = [set(c) for c in css]
    counts = [len(css)]                                  # one solution: one feature per credible set
    return dict(counts=counts, sets=sol_sets, union=set().union(*sol_sets) if sol_sets else set(),
                max_coef=float(np.abs(coef).max()) if len(coef) else np.nan,
                extra=dict(cs_sizes=";".join(str(len(c)) for c in css),
                           n_alternatives=int(np.prod([len(c) for c in css])) if css else 0))


def fit_sparsevb(X, y, task, seed, a):
    out = run_r(R_SPARSEVB, X, y, ["logistic" if task == "classification" else "linear", str(seed)], a.rscript)
    mu = np.array([float(v) for v in out["mu"] if v.strip()]); g = np.array([float(v) for v in out["gamma"] if v.strip()])
    sel = set(np.flatnonzero(g > 0.5).tolist())
    sig = [float(v) for v in out.get("sigma", []) if v.strip()]
    return dict(counts=[len(sel)], sets=[sel], union=sel,
                max_coef=float(np.abs(mu[list(sel)]).max()) if sel else 0.0,
                extra=dict(noise_sd=sig[0]) if sig else {})


def fit_amvi(X, y, task, seed, a):
    if task != "regression":
        raise SystemExit("amvi: regression only")
    sys.path.insert(0, a.amvi_src)
    from amvi import RegressionModel, Settings, fit
    from amvi.initialization import strong_meanfield
    sigma = 1.0 if a.amvi_sigma == "parity" else math.sqrt(1.0 / 5.0)
    model = RegressionModel(X, y, sigma=sigma, tau=1.0, omega=D / X.shape[1])
    _, base, _ = strong_meanfield(model, seed=seed)
    res = fit(model, Settings(max_components=12, max_seconds=600.0), seed=seed + 1, baseline=base)
    q = res["mixture"]
    sets = [set(np.flatnonzero(q.a[k] >= 0.5).tolist()) for k in range(q.a.shape[0])]
    return dict(counts=[len(s) for s in sets], sets=sets, union=set().union(*sets) if sets else set(),
                max_coef=float(np.abs(q.a * q.mu).max()),
                extra=dict(components=int(q.a.shape[0]), weights=";".join(f"{w:.4g}" for w in q.weights),
                           amvi_sigma=a.amvi_sigma))


def fit_l0(X, y, task, seed, a):
    import torch
    torch.set_num_threads(1)
    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.float64)
    n, p = X.shape
    bh, gh, zh = 2.0 / 3.0, -0.1, 1.1
    lam = math.log(p / D - 1.0)
    sets, mx = [], 0.0
    for k in range(K_L0):
        torch.manual_seed(1000 * seed + k)
        la = (0.01 * torch.randn(p, dtype=torch.float64)).requires_grad_(True)
        w = (0.01 * torch.randn(p, dtype=torch.float64)).requires_grad_(True)
        opt = torch.optim.Adam([la, w], lr=0.05)
        for _ in range(3000):
            u = torch.rand(p, dtype=torch.float64).clamp(1e-6, 1 - 1e-6)
            s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + la) / bh)
            gate = (s * (zh - gh) + gh).clamp(0.0, 1.0)
            eta = Xt @ (w * gate)
            nll = (torch.nn.functional.binary_cross_entropy_with_logits(eta, yt, reduction="sum")
                   if task == "classification" else 0.5 * ((yt - eta) ** 2).sum())
            pen = lam * torch.sigmoid(la - bh * math.log(-gh / zh)).sum() + 0.5 * (w ** 2).sum()
            opt.zero_grad(); (nll + pen).backward(); opt.step()
        with torch.no_grad():
            gd = (torch.sigmoid(la) * (zh - gh) + gh).clamp(0.0, 1.0)
            sel = set(torch.nonzero(gd > 0).flatten().tolist())
            sets.append(sel)
            if sel:
                mx = max(mx, float((w * gd).abs().max()))
    return dict(counts=[len(s) for s in sets], sets=sets, union=set().union(*sets), max_coef=mx, extra={})


def fit_gemsspm(X, y, task, seed, a):
    sys.path.insert(0, os.path.join(ROOT, "src", "wrappers"))
    import explicit_mix as em
    sigma = {"parity": 1.0, "oracle": math.sqrt(1.0 / 5.0), "learn": 1.0}.get(a.pm_sigma)
    if a.pm_sigma == "lasso":
        from sklearn.linear_model import LassoCV
        las = LassoCV(cv=5, random_state=seed, max_iter=20000).fit(X, y)
        sigma = math.sqrt(float(((y - las.predict(X)) ** 2).sum()) / max(len(y) - int((las.coef_ != 0).sum()), 1))
    def one(recycle):
        m = em.ExplicitMixture(X, y, K=a.pm_K, sigma=sigma, tau=a.pm_tau, omega=None, a0=1.0, b0=1.0, seed=seed,
                               lik="logistic" if task == "classification" else "gaussian",
                               learn_noise=task == "regression" and a.pm_sigma == "learn", dup_penalty=a.pm_dup)
        if a.pm_K > 1:
            m.init_screened(sweeps=30)
        m.meanfield_multistart(0)
        m.fit(n_iter=300 if a.pm_K > 1 else 200, S=256, coupled=a.pm_K > 1, recycle=recycle)
        return m
    obj4 = lambda mm: float(np.mean([mm.objective_crn(50072 + i, 16384) for i in range(4)]))
    sets_of = lambda mm: [set(np.flatnonzero(mm.alpha[k] >= 0.5).tolist()) for k in range(mm.K)]
    rec = {}
    if a.pm_recycle and a.pm_K > 1:
        # sec. 50.72: the unchanged method on the same seed (should reproduce secs. 50.69 / 50.71), then the recycled fit
        t0 = time.perf_counter(); mb = one(None); tb = time.perf_counter() - t0
        rec.update(base_sets=sets_of(mb), base_obj=obj4(mb), base_seconds=tb,
                   base_weights=";".join(f"{v:.4g}" for v in np.exp(mb.lw)))
        m = one(dict(at=(60, 120, 180), refine=30, M=3, N=8192, dead=0.01, max_attempts=3))
        lg = m.recycle_log
        rec.update(pre_sets=sets_of(m), rec_obj_predrop=obj4(m), rec_tests=len(lg),
                   rec_attempts=len({(e["t"], e["slot"]) for e in lg}), rec_accepted=sum(e["accepted"] for e in lg),
                   rec_acc_small=sum(e["accepted"] and e["proposal"] == "small" for e in lg),
                   rec_acc_large=sum(e["accepted"] and e["proposal"] == "large" for e in lg),
                   rec_acc_resid=sum(e["accepted"] and e["proposal"] == "resid" for e in lg),
                   pre_weights=";".join(f"{v:.4g}" for v in np.exp(m.lw)))
        dr = m.end_drop(M=4, N=16384)
        rec.update(n_dropped=len(dr), dropped_max_weight=max([e["weight"] for e in dr], default=0.0),
                   rec_obj_final=obj4(m))
    else:
        m = one(None)
    w = np.exp(m.lw)
    sets = [set(np.flatnonzero(m.alpha[k] >= 0.5).tolist()) for k in range(m.K)]
    sel = [(k, j) for k in range(m.K) for j in sets[k]]
    keep = [k for k in range(m.K) if w[k] >= 0.01]
    # sec. 50.77 diagnostics: copies = live components whose support equals a heavier live component's
    seen, ncopy = set(), 0
    for k in sorted(keep, key=lambda k: -w[k]):
        s_ = tuple(sorted(sets[k])); ncopy += s_ in seen; seen.add(s_)
    return dict(counts=[len(s_) for s_ in sets], sets=sets, union=set().union(*sets),
                max_coef=float(max(abs(m.mu[k, j]) for k, j in sel)) if sel else 0.0,
                sets_w01=[sets[k] for k in keep],
                extra=dict(components=m.K, weights=";".join(f"{v:.4g}" for v in w), pm_tau=a.pm_tau,
                           pm_sigma=a.pm_sigma if task == "regression" else "", omega_mean=m.a / (m.a + m.b),
                           max_alpha_mu=float(np.abs(m.alpha * m.mu).max()), n_comp_w01=len(keep),
                           sigma_hat=m.sigma_hat() if task == "regression" else np.nan,
                           share2_w01=float(np.mean([len(sets[k]) >= 2 for k in keep])) if keep else 0.0,
                           copies_w01=ncopy, distinct_w01=len(seen), collision=m.dup_collision(), pm_dup=a.pm_dup),
                rec=rec)


FIT = dict(susie=fit_susie, sparsevb=fit_sparsevb, amvi=fit_amvi, l0=fit_l0, gemsspm=fit_gemsspm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(FIT))
    ap.add_argument("--dataset", required=True, choices=["diabetes", "preterm"])
    ap.add_argument("--labels", required=True, choices=["real", "semi", "semireg"])
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--amvi-sigma", dest="amvi_sigma", choices=["parity", "oracle"], default="parity")
    ap.add_argument("--amvi-src", dest="amvi_src",
                    default=os.path.expanduser("~/amvi_compare/adaptive-mixture-spike-slab/src"))
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--pm-K", dest="pm_K", type=int, default=12, help="sec. 50.68: GEMSS-pm components")
    ap.add_argument("--pm-tau", dest="pm_tau", type=float, default=1.0, help="sec. 50.68: GEMSS-pm slab s.d.")
    ap.add_argument("--pm-sigma", dest="pm_sigma", choices=["parity", "oracle", "learn", "lasso"], default="parity",
                    help="sec. 50.68: GEMSS-pm noise s.d. in regression (1 or sqrt(1/5)); sec. 50.70: learn, lasso")
    ap.add_argument("--pm-recycle", dest="pm_recycle", action="store_true",
                    help="sec. 50.72: recycle dead components during the fit, end-drop by Li et al.'s margin")
    ap.add_argument("--pm-dup", dest="pm_dup", type=float, default=0.0,
                    help="sec. 50.77: lambda (nats) of the penalty on identical supports; 0 = off")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from d_select import real_data
    from sklearn.preprocessing import StandardScaler
    df, y_real, _ = real_data(a.dataset)
    X = np.nan_to_num(StandardScaler().fit_transform(df.values.astype(float)))
    n, p = X.shape
    R = np.nan_to_num(np.corrcoef(X, rowvar=False))
    task = "regression" if a.labels == "semireg" else "classification"
    rows = []
    for seed in a.seeds:
        if a.labels == "semi":
            y, eff, b = cp.semi_labels(X, a.dataset, seed)
        elif a.labels == "semireg":
            y, eff, b = cp.semi_reg_labels(X, a.dataset, seed)
        else:
            y, eff, b = y_real, np.array([], int), np.array([])
        t0 = time.perf_counter()
        r = FIT[a.method](X, y, task, seed, a)
        secs = time.perf_counter() - t0
        cnt = np.array(r["counts"])
        hit = lambda S: int(sum(any(abs(R[e, j]) >= 0.9 for j in S) for e in eff)) if len(eff) else np.nan
        prior = a.method + (f"_{a.amvi_sigma}" if a.method == "amvi" else "")
        if a.method == "gemsspm":
            prior = f"gemsspm_K{a.pm_K}_tau{a.pm_tau:g}" + (f"_{a.pm_sigma}" if task == "regression" and a.pm_sigma != "parity" else "")
            if a.pm_dup > 0:                            # sec. 50.77
                prior += f"_dup{a.pm_dup:g}"
            rc = r.pop("rec", {})
            if rc:                                      # sec. 50.72
                prior += "_rec"
                bu, pu = set().union(*rc.pop("base_sets")), set().union(*rc.pop("pre_sets"))
                r["extra"].update(base_union=len(bu), base_found=hit(bu), pre_union=len(pu), pre_found=hit(pu),
                                  lost_in_drop=";".join(map(str, sorted(e for e in eff if not any(abs(R[e, j]) >= 0.9 for j in r["union"])
                                                                     and any(abs(R[e, j]) >= 0.9 for j in pu)))), **rc)
            if task == "regression":                    # sec. 50.70: the true noise s.d. on the standardised y
                y_raw = X[:, eff] @ b + np.random.default_rng((cp.XCODE[a.dataset], 50053, seed)).normal(0.0, 1.0, n)
                r["extra"]["sigma_true"] = 1.0 / float(y_raw.std())
            sw = r.pop("sets_w01")
            uw = set().union(*sw) if sw else set()
            r["extra"].update(union_w01=len(uw), found_w01=hit(uw))
        rows.append(dict(dataset=a.dataset, labels=a.labels, prior=prior, var_spike=np.nan, var_slab=np.nan,
                         ssl_lam0=np.nan, ssl_lam1=np.nan, seed=seed, n=n, p=p,
                         median_count=float(np.median(cnt)) if len(cnt) else 0.0,
                         mean_count=float(cnt.mean()) if len(cnt) else 0.0,
                         share2plus=float(np.mean(cnt >= 2)) if len(cnt) else 0.0,
                         share3plus=float(np.mean(cnt >= 3)) if len(cnt) else 0.0, padding_share=0.0,
                         top_abs_mu=r["max_coef"], max_abs_mu=r["max_coef"], union_direct=len(r["union"]),
                         planted_found_union=hit(r["union"]),
                         planted_found_median=float(np.median([hit(S) for S in r["sets"]])) if len(eff) and r["sets"] else np.nan,
                         counts=";".join(map(str, cnt)), solutions="|".join(",".join(map(str, sorted(S))) for S in r["sets"]),
                         planted=";".join(map(str, eff)), fit_seconds=secs, **r["extra"]))
        print(f"  {a.method} {a.dataset} {a.labels} seed {seed}: counts {[int(c) for c in cnt[:12]]} union {len(r['union'])}"
              + (f" planted found {rows[-1]['planted_found_union']}" if len(eff) else "") + f" ({secs:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
