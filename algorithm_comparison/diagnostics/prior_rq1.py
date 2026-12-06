"""Plan sec. 50, stage 1b: the prior as a design choice on the RQ1 benchmark generator.

Data: generate_overlapping_dataset as in E1c and coupling_probe.py (n 100, p 200, 3 planted solutions of D = 10,
latent rank 2, overlap 4, noise s.d. 0.05, Gaussian), seeds 1..25; X and y as generated.
Fit: d_select.fit_arm (F3J = ngvi, K 12, RQ3 hyperparameters incl. slab 32, 1/L step rule), the prior from
--prior/--var-spike/--t-df/--t-scale exactly as in stage 1a (d_select.prior_hp). The K raw top-D supports are
clustered to m = 3 solutions (cluster_supports, as in RQ1).
Per seed: union-F1 of the 3 solutions against the union of the planted features (calculate_metrics, as in the
paper), planted_recovery = mean over the 3 planted solutions of the best Jaccard among the returned solutions,
n_planted_found = planted solutions matched at Jaccard >= 0.8, n_distinct_raw.
Usage: prior_rq1.py --prior mc|exact|ss|student [--var-spike s] [--t-df v --t-scale s] --seeds 1 .. 25 --out x.csv

Stage 1c (sec. 50.6) adds other designs; the defaults reproduce stage 1b exactly:
  --generator latent|equicorr|distinct  generate_overlapping_dataset (default), its block-equicorrelation variant, or
                                        generate_distinct_solutions (3 disjoint blocks of D, each a full solution in
                                        which every feature is needed)
  --rank r (latent), --binarize (classification: Bernoulli likelihood, as in the paper's classification RQs),
  --n, --p (p >> n). Extra metrics: n_planted_found50 (Jaccard >= 0.5), share_signal (mean share of signal
  features in the returned solutions).

Sec. 50.8 (diagnosing why planted solutions are not recovered) adds
  --noise unit|eb|oracle   GEMSS's fixed noise variance 1 (default); empirical Bayes inside the loop (started at 1);
                           or fixed at the oracle = mean OLS residual variance of the planted solutions (regression)
  --init default|planted   GEMSS's random start, or the K components started at the planted solutions (round robin,
                           OLS coefficients on the solution's features, 0 elsewhere)
  and records the raw components' match (planted_recovery_raw, n_planted_found_raw), the final noise variance and
  the run's objective under the fitted model (elbo_model, comparable across starts and noise variances).

Sec. 50.10 (likelihood tempering towards an external noise estimate) adds
  --noise lasso            fixed at the CV-lasso estimate sigma2_lasso = RSS / (n - df) (LassoCV, 5 folds, on X, y;
                           computed and recorded for every run as lasso_var)
  --noise temper-lasso     sigma^2 moved geometrically from 1 (GEMSS) to sigma2_lasso over the first --temper-T steps
  --noise temper-oracle    the same path to the oracle (ceiling)

Sec. 50.18 (noise and spike width as per-component latents; user 2026-11-30: "build and test") adds
  --latent fixed|prop|free  every component gets its own noise variance sigma^2_k (latent coordinate u = log sigma^2,
                           started at GEMSS's 1, prior N(0, 3^2)); spike s.d. 'fixed' at --var-spike (independent
                           prior), 'prop' = var_spike * sigma_k with slab var_slab * sigma_k (conjugate scaling), or
                           'free' = a further latent coordinate w = log s, started at --var-spike, prior
                           N(log 0.1, 2^2). Normalised densities. Unit noise (--noise unit) only.
  and records per component (in component order): lat_sigma2, lat_sd_log_sigma2, lat_spike, lat_alpha and the raw
  top-D supports (raw_supports), plus the planted solutions (planted) and each one's OLS residual variance
  (oracle_each).

Sec. 50.22 (units test; user 2026-12-01: "go") adds
  --y-mult c               y multiplied by c before fitting (the units of y; supports and metrics are unchanged by it)
  --y-std                  y divided by its s.d. (no centring), the unit-free input; recorded: y_mult, y_std, y_sd_raw
                           (sec. 50.24: --y-std and --y-mult combine: y / sd(y) * c, i.e. the scale sd(y) / c)

Sec. 50.24 (learned prior-to-noise ratio, shared vs per-component; user 2026-12-01: "go") adds
  --latent ratio           spike s.d. r * sigma with the ratio r latent (started at --var-spike), slab var_slab * sigma
  --latent-noise learn|fixed  sigma^2 latent (default, as sec. 50.18) or fixed at 1 (on y / sd(y): sigma = sd(y))
  --latent-shared          the latent scales are one factor shared by all components
  and records lat_ratio (spike / sigma per component), latent_noise, latent_shared.

Sec. 50.26 (factorial; user 2026-12-01: "go for factorial design") adds
  --y-noise s              response noise N(0, (s * sd(clean y))^2) added to y before any scaling, drawn from
                           default_rng(10000 + seed) (the same draw as tuned_compare.py R8b); recorded as y_noise

Sec. 50.55 (candidate priors in the full classification evaluation; user 2026-12-06: "C for sure, if you can use time
while building, do it") adds
  --prior ssl --ssl-lam0 l0 --ssl-lam1 l1   the spike-and-slab LASSO prior (sec. 50.48; kink smoothed at 1 / lam0)
  and, for every run, the cores: per component the coefficients outside the spike (|mu| >= the prior's equal-weight
  spike-slab crossover; for --latent ratio, each component's learned spike), and the core metrics: core_union_f1 /
  core_precision / core_recall (union of all components' cores vs the union of the planted features), core_union_size,
  core_count_median, core_planted_recovery (mean over planted solutions of the best Jaccard among component cores).
  Top-D metrics are unchanged (sec. 50.41: they reward padding; secondary from sec. 50.55 on).

Sec. 50.38 (joint vs independent fits under the adopted defaults; user 2026-12-05: "go") adds
  --arm F3J|F3Ens          the joint fit (default) or K independent fits of the same model (d_select.fit_arm, ARMS of
                           realdata_pairs.py: ngvi_dec, 16 draws per component); with --latent each independent fit
                           learns its own scales (--latent-shared is refused); recorded as arm
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for q in (ROOT, HERE):
    sys.path.insert(0, q)
import d_select as ds                                   # noqa: E402
from src.hard_data_factory import (generate_overlapping_dataset, generate_overlapping_dataset_equicorr,  # noqa: E402
                                   generate_distinct_solutions)
from src.evaluation import calculate_metrics            # noqa: E402
from ensemble_parity import cluster_supports            # noqa: E402
from sklearn.linear_model import LinearRegression, LassoCV  # noqa: E402

D, M, K = 10, 3, 12


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def make_data(a, seed, binarize=None):
    b = a.binarize if binarize is None else binarize
    if a.generator == "latent":
        return generate_overlapping_dataset(
            n_samples=a.n, n_features=a.p, n_solutions=3, sparsity=D, latent_rank=a.rank, overlap=a.overlap,
            noise_std=0.05, nan_ratio=0.0, binarize=b, nonlinear=False, noise_dist="gauss", seed=seed)
    if a.generator == "equicorr":
        return generate_overlapping_dataset_equicorr(
            n_samples=a.n, n_features=a.p, n_solutions=3, sparsity=D, overlap=a.overlap, noise_std=0.05,
            nan_ratio=0.0, binarize=b, nonlinear=False, noise_dist="gauss", seed=seed)
    return generate_distinct_solutions(n_samples=a.n, n_features=a.p, n_solutions=3, sparsity=D, noise_std=0.05,
                                       binarize=b, seed=seed)


def binarize_like_generator(y):
    """Sec. 50.30: the generators' own threshold (hard_data_factory._finalize_response, binary_response_ratio 0.5)."""
    yp = 1.0 / (1.0 + np.exp(-y))
    return (yp > np.quantile(yp, 0.5)).astype(float)


def task_data(a, seed):
    """X, y (with response or label noise), truth, planted for one seed. Shared with separability.py (sec. 50.32)."""
    if a.binarize and a.y_noise > 0:                    # sec. 50.30: label noise = response noise before the threshold
        X, y, truth, planted = make_data(a, seed, binarize=False)
        y = y + np.random.default_rng(10000 + seed).normal(0.0, a.y_noise * float(np.std(y)), size=len(y))
        y = binarize_like_generator(y)
    else:
        X, y, truth, planted = make_data(a, seed)
    if a.y_noise > 0 and not a.binarize:                # sec. 50.26: response noise (as tuned_compare R8b)
        y = y + np.random.default_rng(10000 + seed).normal(0.0, a.y_noise * float(np.std(y)), size=len(y))
    return X, y, truth, planted


def info_cols(a, W, X):
    """Sec. 50.34: information per observation and per coefficient at the fit, one formula for both tasks. Weight
    w_i = p_i (1 - p_i) at each component's mean (logistic; logits X mu_k) or 1 / sigma^2 (regression). lat_wbar =
    mean_i w_i, lat_info = mean_j sum_i w_i x_ij^2; both alpha-weighted over components. Empty unless --latent."""
    L = getattr(W, "latent_", None) if a.latent != "none" else None
    if not L:
        return dict(lat_wbar="", lat_info="")
    Xf, mu, al = np.asarray(X, float), np.asarray(W.mu_, float), np.asarray(W.alpha_, float)
    if a.binarize:
        pr = 1.0 / (1.0 + np.exp(-(Xf @ mu.T)))                       # (n, K)
        w = pr * (1.0 - pr)
    else:
        w = np.tile(1.0 / np.asarray(L["sigma2"], float), (Xf.shape[0], 1))
    wbar = float((w.mean(0) * al).sum())
    info = float((((Xf ** 2).T @ w).mean(0) * al).sum())                # (p, K) -> mean over coefficients
    return dict(lat_wbar=f"{wbar:.6g}", lat_info=f"{info:.6g}")


def cores_cols(a, W, truth, pl, P):
    """Sec. 50.55: per-component cores (coefficients outside the spike) and the core metrics."""
    import math
    from core_padding import crossover
    mu = np.abs(np.asarray(W.mu_, float))
    L = getattr(W, "latent_", None) if a.latent != "none" else None
    if getattr(a, "ssl", None):
        l0, l1 = a.ssl["lam0"], a.ssl["lam1"]
        thr = np.full(mu.shape[0], math.log(l0 / l1) / (l0 - l1))
    elif L:
        sig = np.sqrt(np.asarray(L["sigma2"], float))
        thr = np.array([crossover(sk, 32.0 * sg if a.latent in ("prop", "ratio") else 32.0)
                        for sk, sg in zip(L["spike"], sig)])
    else:
        thr = np.full(mu.shape[0], crossover(a.var_spike or 0.1, a.var_slab or 32.0))
    cores = [set(np.flatnonzero(mu[k] >= thr[k]).tolist()) for k in range(mu.shape[0])]
    U = set().union(*cores)
    tp = len(U & truth)
    prec = tp / len(U) if U else 0.0
    rec = tp / len(truth) if truth else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    rcv = [max((jac(s, c) for c in cores if c), default=0.0) for s in pl]
    return dict(core_union_f1=f1, core_precision=prec, core_recall=rec, core_union_size=len(U),
                core_count_median=float(np.median([len(c) for c in cores])), core_planted_recovery=float(np.mean(rcv)),
                core_threshold=float(np.median(thr)), prior_name=a.prior_name,
                ssl_lam0=a.ssl["lam0"] if getattr(a, "ssl", None) else np.nan,
                ssl_lam1=a.ssl["lam1"] if getattr(a, "ssl", None) else np.nan,
                cores=";".join(",".join(map(str, sorted(c))) for c in cores))


def lat_cols(a, W, raw, oracle_each, pl):
    """Sec. 50.18 columns (empty strings when --latent none, so all CSVs share the header)."""
    L = getattr(W, "latent_", None) if a.latent != "none" else None
    j = lambda v: ";".join(f"{x:.6g}" for x in v)
    return dict(latent=a.latent, latent_noise=a.latent_noise if L else "", latent_shared=a.latent_shared if L else "",
                latent_noise_start=a.latent_noise_start if L else "",
                lat_ratio=j(L["ratio"]) if L else "",
                lat_sigma2=j(L["sigma2"]) if L else "", lat_sd_log_sigma2=j(L["sd_log_sigma2"]) if L else "",
                lat_spike=j(L["spike"]) if L else "", lat_alpha=j(L["alpha"]) if L else "",
                raw_supports=";".join(",".join(map(str, r)) for r in raw), oracle_each=j(oracle_each),
                planted=";".join(",".join(map(str, sorted(b))) for b in pl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", choices=["mc", "exact", "ss", "student", "ssl"], default="mc")
    ap.add_argument("--ssl-lam0", dest="ssl_lam0", type=float, default=141.4, help="sec. 50.55")
    ap.add_argument("--ssl-lam1", dest="ssl_lam1", type=float, default=1.0, help="sec. 50.55")
    ap.add_argument("--var-spike", dest="var_spike", type=float, default=None)
    ap.add_argument("--t-df", dest="t_df", type=float, default=3.0)
    ap.add_argument("--t-scale", dest="t_scale", type=float, default=1.0)
    ap.add_argument("--t-eb", dest="t_eb", choices=["none", "scale", "both"], default="none")
    ap.add_argument("--t-eb-lr", dest="t_eb_lr", type=float, default=0.005)
    ap.add_argument("--t-df-max", dest="t_df_max", type=float, default=10.0)
    ap.add_argument("--overlap", type=int, default=4)
    ap.add_argument("--generator", choices=["latent", "equicorr", "distinct"], default="latent")
    ap.add_argument("--rank", type=int, default=2)
    ap.add_argument("--binarize", action="store_true")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--p", type=int, default=200)
    ap.add_argument("--noise", choices=["unit", "eb", "oracle", "lasso", "temper-lasso", "temper-oracle"],
                    default="unit")
    ap.add_argument("--temper-T", dest="temper_T", type=int, default=4000)
    ap.add_argument("--init", choices=["default", "planted"], default="default")
    ap.add_argument("--latent", choices=["none", "fixed", "prop", "free", "ratio"], default="none")
    ap.add_argument("--latent-noise", dest="latent_noise", choices=["learn", "fixed"], default="learn")
    ap.add_argument("--latent-shared", dest="latent_shared", action="store_true")
    ap.add_argument("--latent-noise-start", dest="latent_noise_start", choices=["unit", "oracle"], default="unit",
                    help="sec. 50.36: with --latent-noise fixed, sigma^2 = 1 (unit; on y / sd(y) this is var y) or the "
                         "oracle (mean OLS residual variance of the planted solutions, in the current units of y)")
    ap.add_argument("--y-mult", dest="y_mult", type=float, default=1.0)
    ap.add_argument("--y-std", dest="y_std", action="store_true")
    ap.add_argument("--y-noise", dest="y_noise", type=float, default=0.0)
    ap.add_argument("--arm", choices=["F3J", "F3Ens"], default="F3J", help="sec. 50.38")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 26)))
    ap.add_argument("--n-iter", dest="n_iter", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.var_slab = None
    a.prior_name = a.prior
    if a.prior == "ssl":                                # sec. 50.55: built as 'ss', then replaced by the SSL prior
        a.prior, a.ssl = "ss", dict(lam0=a.ssl_lam0, lam1=a.ssl_lam1, eps_rel=1.0)
    torch.set_num_threads(1)
    rows = []
    for seed in a.seeds:
        X, y, truth, planted = task_data(a, seed)
        y_sd_raw = float(np.std(y))
        if (a.y_std or a.y_mult != 1.0) and a.binarize:
            raise SystemExit("--y-mult / --y-std: regression only")
        if a.y_std:                                     # sec. 50.22: unit-free input
            y = y / y_sd_raw
        if a.y_mult != 1.0:                             # sec. 50.22: the units of y (sec. 50.24: also after --y-std)
            y = y * a.y_mult
        task = "classification" if a.binarize else "regression"
        P = X.shape[1]
        pl = [list(v) for v in (planted.values() if isinstance(planted, dict) else planted)]
        ols = [LinearRegression(fit_intercept=False).fit(X[:, b], y) for b in pl]
        oracle_each = [float(np.mean((y - m.predict(X[:, b])) ** 2)) for m, b in zip(ols, pl)]
        oracle = float(np.mean(oracle_each))
        las = LassoCV(cv=5, random_state=seed, max_iter=20000).fit(X, y)
        lasso_var = float(((y - las.predict(X)) ** 2).sum()) / max(len(y) - int((las.coef_ != 0).sum()), 1)
        a.noise_opts = {"unit": None, "eb": dict(mode="eb", start=1.0), "oracle": dict(mode="fixed", var=oracle),
                        "lasso": dict(mode="fixed", var=lasso_var),
                        "temper-lasso": dict(mode="temper", start=1.0, var=lasso_var, T=a.temper_T),
                        "temper-oracle": dict(mode="temper", start=1.0, var=oracle, T=a.temper_T)}[a.noise]
        if a.latent != "none" and a.noise != "unit":
            raise SystemExit("--latent replaces the noise setting: use --noise unit")
        a.latent_opts = None if a.latent == "none" else dict(width=a.latent, noise=a.latent_noise, shared=a.latent_shared)
        if a.latent_noise_start == "oracle":            # sec. 50.36: sigma fixed at the true noise level
            if a.latent == "none" or a.latent_noise != "fixed" or a.binarize:
                raise SystemExit("--latent-noise-start oracle: regression with --latent and --latent-noise fixed only")
            a.latent_opts["noise_start"] = oracle
        a.init_mu = None
        if a.init == "planted":
            mu = np.zeros((K, P))
            for k in range(K):
                mu[k, pl[k % len(pl)]] = ols[k % len(pl)].coef_
            a.init_mu = mu
        raw, _, elbo, secs = ds.fit_arm(X, y, task, a.arm, D, seed, K, M, a.n_iter, a)
        sols = cluster_supports(raw, P, M, D)
        uf = calculate_metrics(sols, set(truth), P)["F1_Score"]
        ret = [v["support"] for v in sols.values() if v.get("support")]
        best = [max((jac(s, r) for r in ret), default=0.0) for s in pl]
        best_raw = [max((jac(s, r) for r in raw), default=0.0) for s in pl]
        W = ds.LAST_WRAPPER
        core_cols = cores_cols(a, W, set(truth), pl, P)
        nh = getattr(W, "noise_hist_", [])
        rows.append(dict(prior=a.prior, var_spike=a.var_spike or 0.1,
                         t_df=a.t_df if a.prior == "student" else None,
                         t_scale=a.t_scale if a.prior == "student" else None,
                         t_eb=a.t_eb if a.prior == "student" else None, **ds.eb_final(), overlap=a.overlap, seed=seed, K=K, m=M,
                         generator=a.generator, rank=a.rank, task=task, n=X.shape[0], p=P,
                         union_f1=uf, planted_recovery=float(np.mean(best)), n_planted_found=int(sum(b >= 0.8 for b in best)),
                         n_planted_found50=int(sum(b >= 0.5 for b in best)),
                         noise=a.noise, init=a.init, oracle_var=oracle, lasso_var=lasso_var,
                         y_mult=a.y_mult, y_std=a.y_std, y_sd_raw=y_sd_raw, y_noise=a.y_noise,
                         temper_T=a.temper_T if a.noise.startswith("temper") else None,
                         noise_var_final=(nh[-1][1] if nh else (a.noise_opts or {}).get("var", 1.0)),
                         elbo_model=getattr(W, "elbo_model_", np.nan),
                         planted_recovery_raw=float(np.mean(best_raw)),
                         n_planted_found_raw=int(sum(b >= 0.8 for b in best_raw)),
                         share_signal=float(np.mean([len(set(r) & set(truth)) / len(r) for r in ret])) if ret else np.nan,
                         n_distinct_raw=len(set(raw)), elbo=elbo, fit_seconds=secs, **lat_cols(a, W, raw, oracle_each, pl), **info_cols(a, W, X),
                         solutions=";".join(",".join(map(str, sorted(s))) for s in ret), arm=a.arm, **core_cols))
        print(f"  {a.prior} spike {a.var_spike} t({a.t_df},{a.t_scale}) seed {seed}: union-F1 {uf:.3f} "
              f"planted {np.mean(best):.2f} found {rows[-1]['n_planted_found']} ({secs:.0f}s)", flush=True)
        save_rows(rows, a.out)
    if not save_rows(rows, a.out):
        raise SystemExit(f"could not write {a.out}")


def save_rows(rows, out):
    """Write all rows so far atomically (temporary file + rename). A failed write (e.g. disk full, sec. 50.26: the
    in-place rewrite truncated 27 files to 0 bytes) leaves the previous file intact; the run continues and the next
    seed retries. Returns True on success."""
    tmp = out + ".tmp"
    try:
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, out)
        return True
    except OSError as e:
        print(f"  WARNING: writing {out} failed ({e}); continuing, will retry", flush=True)
        return False


if __name__ == "__main__":
    main()
