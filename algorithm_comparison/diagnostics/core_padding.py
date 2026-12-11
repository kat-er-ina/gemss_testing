"""Plan sec. 50.41: is published GEMSS's extra spread on real data in the padding or in the cores? (user 2026-12-05: "go")

Fits (mode fit): full data, X standardised on all samples as in the published protocol (rq2_honest.py), datasets
diabetes and preterm, methods GEMSS_default (published code, spike 0.1) and F3J_03 (the adopted classification
default), both through rq2_honest.fit_method (torch and numpy seed = seed), K 12, D 10, seeds 1-10.

Per component k: support S_k = top-D by |mu_k| (the harness readout; checked against the wrapper's own supports);
core C_k = {j in S_k : |mu_kj| >= thr}; padding P_k = S_k minus C_k. thr = 0.1 on the standardised features (primary;
0.05 and 0.2 as sensitivity). Descriptive, added after the brief: thr = 3 x the method's own spike s.d. (0.3 published,
0.09 F3J; label 'own'), because the two spikes differ 3x and a common threshold may count the published spike's spread
as core.
Per fit and threshold: mean pairwise 1 - Jaccard over the K components of the full lists (dis_full), the cores
(dis_core) and the paddings (dis_pad); pairs of two empty sets are skipped and counted; mean core size; distinct full
lists and distinct non-empty cores; share of the differing features (S_a xor S_b, summed over pairs) that are padding
in the component holding them (pad_share_of_diff); the m = 8 clustered solutions' dissimilarity (dis_clustered, the
sec. 50.40 quantity); the mean univariate association percentile (|AUC - 0.5| ranked among the p features) of core and
of padding occurrences. Component means saved to <out>.npz.

Readings (mode analyze; fixed in the brief, user 2026-12-05: "go"), per dataset at thr 0.1, paired by seed index,
diff = dis_core(published) - dis_core(F3J_03) with its 95 % CI:
  PADDING     diff < 0.05 or the CI includes 0, while the full lists stay far apart (dis_full published - F3J_03
              >= 0.1 with the CI excluding 0; otherwise reported as 'full-list gap not reproduced')
  REAL CORES  diff >= 0.1 with the CI excluding 0
  otherwise   PARTLY CORES
Supporting: between-seed reproducibility per method (mean Jaccard over seed pairs of the union of cores and of the
union of paddings); association percentiles; pad_share_of_diff.

Usage: core_padding.py fit --dataset diabetes --method GEMSS_default --seeds 1 .. 10 --out x.csv
       core_padding.py analyze --dir <dir with CP_*.csv>

Sec. 50.43 (why at most one coefficient per component outside the spike on real data; user 2026-12-05: "go"):
  core_padding.py count --dataset diabetes --prior mc|exact|ss --var-spike s --labels real|semi --seeds ... --out x.csv
  F3J classification fits (d_select.fit_arm: ngvi, Bernoulli, 1/L, K 12, D 10, slab 32) with the prior and spike given;
  labels 'real' (the dataset's labels, one fit per torch seed) or 'semi' (one replicate per seed: S = 5 effect columns
  drawn uniformly among non-constant columns of the standardised X, b_j ~ N(0, 1) rescaled so that the sample variance
  of X b is 4, y ~ Bernoulli(sigmoid(X b)); data seed (dataset code, 50043, replicate); torch seed = replicate).
  Per component: the number of coefficients outside the spike, |mu_j| >= the crossover of the equal-weight spike and
  slab densities (s.d. s and 32; 0.040 / 0.112 / 0.340 at s 0.01 / 0.03 / 0.1); on semi labels also the planted effects
  found among them (the effect column or a near-duplicate, |r| >= 0.9). Component means saved to <out>.npz.
  core_padding.py count-analyze --dir <dir with CC_*.csv>   (readings in count_analyze's docstring)
"""
import argparse, glob, itertools, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for q in (ROOT, HERE, os.path.join(ROOT, "scripts")):
    sys.path.insert(0, q)

D, K, M = 10, 12, 8
THRS = [("0.1", None), ("0.05", None), ("0.2", None), ("own", None)]
SPIKE = {"GEMSS_default": 0.1, "F3J_03": 0.03}


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else None


def mean_dis(sets):
    """Mean pairwise 1 - Jaccard; pairs of two empty sets skipped. Returns (mean, skipped pairs)."""
    v, skip = [], 0
    for a, b in itertools.combinations(sets, 2):
        j = jac(a, b)
        if j is None:
            skip += 1
        else:
            v.append(1 - j)
    return (float(np.mean(v)) if v else np.nan), skip


def thr_value(label, method):
    return 3 * SPIKE[method] if label == "own" else float(label)


def fit_mode(a):
    import torch                                                    # noqa: F401  (seeded inside fit_method)
    import run_rq3_clean as rq3
    from rq2_honest import fit_method
    from d_select import real_data
    from ensemble_parity import cluster_supports
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    df, y, fnames = real_data(a.dataset)
    X = np.nan_to_num(StandardScaler().fit_transform(df.values.astype(float)))
    n, p = X.shape
    assoc = np.array([abs(roc_auc_score(y, X[:, j]) - 0.5) if X[:, j].std() > 0 else 0.0 for j in range(p)])
    pct = (pd.Series(assoc).rank(method="average").values - 0.5) / p      # 0..1, high = strong univariate signal
    rows, mus = [], {}
    for seed in a.seeds:
        t0 = time.perf_counter()
        import rq2_honest
        raw = fit_method(a.method, X, y, seed)[a.method]
        w = rq2_honest.LAST_WRAPPER
        mu = np.asarray(w.mu_, float)
        mus[f"seed{seed}"] = mu
        S = [set(np.argsort(np.abs(mu[k]))[::-1][:D].tolist()) for k in range(mu.shape[0])]
        mismatch = sum(set(r) != s for r, s in zip(raw, S)) if len(raw) == len(S) else -1
        cl = [sorted(v["support"]) for v in cluster_supports([tuple(sorted(s)) for s in S], p, M, D).values()
              if v.get("support")]
        dis_full, _ = mean_dis(S)
        for lab, _ in THRS:
            thr = thr_value(lab, a.method)
            C = [{j for j in s if abs(mu[k, j]) >= thr} for k, s in enumerate(S)]
            P = [s - c for s, c in zip(S, C)]
            dis_core, skip_c = mean_dis(C)
            dis_pad, skip_p = mean_dis(P)
            npad = ntot = 0
            for x, z in itertools.combinations(range(len(S)), 2):
                for j in S[x] ^ S[z]:
                    h = x if j in S[x] else z
                    ntot += 1; npad += j not in C[h]
            core_occ = [pct[j] for c in C for j in c]; pad_occ = [pct[j] for q in P for j in q]
            rows.append(dict(dataset=a.dataset, method=a.method, seed=seed, thr=lab, thr_value=thr, n=n, p=p,
                             dis_full=dis_full, dis_core=dis_core, dis_pad=dis_pad, skipped_core_pairs=skip_c,
                             skipped_pad_pairs=skip_p, core_size=float(np.mean([len(c) for c in C])),
                             n_distinct_full=len({tuple(sorted(s)) for s in S}),
                             n_distinct_core=len({tuple(sorted(c)) for c in C if c}),
                             pad_share_of_diff=npad / ntot if ntot else np.nan,
                             dis_clustered=rq3.dissim_stats(cl)[0], n_clustered=len(cl),
                             assoc_pct_core=float(np.mean(core_occ)) if core_occ else np.nan,
                             assoc_pct_pad=float(np.mean(pad_occ)) if pad_occ else np.nan,
                             readout_mismatch=mismatch,
                             cores=";".join(",".join(map(str, sorted(c))) for c in C),
                             paddings=";".join(",".join(map(str, sorted(q))) for q in P),
                             seconds=time.perf_counter() - t0))
        r = rows[-len(THRS)]
        print(f"  {a.dataset} {a.method} seed {seed}: full {r['dis_full']:.2f} core {r['dis_core']:.2f} "
              f"pad {r['dis_pad']:.2f} core size {r['core_size']:.1f} clustered {r['dis_clustered']:.2f} "
              f"({r['seconds']:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
        np.savez_compressed(a.out.replace(".csv", ".npz"), **mus)


def _ci(x):
    from scipy import stats
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def sets_of(s):
    return [set(int(j) for j in c.split(",") if j != "") for c in str(s).split(";")] if isinstance(s, str) else []


def analyze_mode(a):
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(a.dir, "CP_*.csv")) if os.path.getsize(f) > 0],
                  ignore_index=True)
    cols = ["dis_full", "dis_core", "dis_pad", "core_size", "n_distinct_full", "n_distinct_core", "pad_share_of_diff",
            "dis_clustered", "assoc_pct_core", "assoc_pct_pad", "skipped_core_pairs"]
    print(f"readout mismatches (should be 0): {int((d.readout_mismatch != 0).sum())}")
    for ds, g in d.groupby("dataset"):
        print(f"\n================ {ds} (n {g.n.iloc[0]}, p {g.p.iloc[0]}); seeds per method "
              f"{g[g.thr == '0.1'].groupby('method').size().to_dict()}")
        for lab in ["0.1", "0.05", "0.2", "own"]:
            gg = g[g.thr.astype(str) == lab]
            print(f"-- core threshold {lab}{' (primary)' if lab == '0.1' else (' (descriptive, 3 x own spike)' if lab == 'own' else ' (sensitivity)')}")
            print(gg.groupby("method")[cols].mean().round(3).to_string())
            pv = {c: gg.pivot_table(index="seed", columns="method", values=c) for c in ("dis_core", "dis_full", "dis_pad")}
            if not {"GEMSS_default", "F3J_03"} <= set(pv["dis_core"].columns):
                continue
            res = {}
            for c in ("dis_core", "dis_full", "dis_pad"):
                if not {"GEMSS_default", "F3J_03"} <= set(pv[c].columns):      # e.g. an empty padding at thr 0.05
                    res[c] = (np.nan,) * 3
                    print(f"   published - F3J_03 {c:9s}: n/a (empty sets for one method)")
                    continue
                x = (pv[c]["GEMSS_default"] - pv[c]["F3J_03"]).dropna()
                res[c] = _ci(x) if len(x) >= 2 else (np.nan,) * 3
                print(f"   published - F3J_03 {c:9s}: {res[c][0]:+.3f} [{res[c][1]:+.3f}, {res[c][2]:+.3f}] ({len(x)} seeds)")
            if lab == "0.1":
                m, lo, hi = res["dis_core"]
                fm, flo, _ = res["dis_full"]
                if m >= 0.1 and lo > 0:
                    verdict = "REAL CORES"
                elif m < 0.05 or (lo <= 0 <= hi):
                    verdict = "PADDING" if (fm >= 0.1 and flo > 0) else "PADDING-like cores, but full-list gap not reproduced"
                else:
                    verdict = "PARTLY CORES"
                print(f"   -> {ds}: {verdict}")
        # descriptive, added after the one-seed smoke test showed that the two methods' coefficient scales differ ~10x:
        # the magnitude profile of each component's sorted |mu| (from the saved means)
        for meth in ("GEMSS_default", "F3J_03"):
            f = os.path.join(a.dir, f"CP_{ds}_{meth}.npz")
            if not os.path.exists(f):
                continue
            A = np.concatenate([np.sort(np.abs(v), 1)[:, ::-1] for v in np.load(f).values()])     # (seeds x K, p)
            own = 3 * SPIKE[meth]
            print(f"   |mu| profile {meth:13s} (median over {A.shape[0]} components): ranks 1/2/3/5/10/11 "
                  + " ".join(f"{np.median(A[:, i]):.3f}" for i in (0, 1, 2, 4, 9, 10))
                  + f"; rank1/rank2 {np.median(A[:, 0] / A[:, 1]):.2f}; rank10/rank11 {np.median(A[:, 9] / A[:, 10]):.3f}"
                  + f"; per component #|mu| >= 3 x own spike ({own:g}) {np.mean((A >= own).sum(1)):.2f}"
                  + f" [0: {np.mean((A >= own).sum(1) == 0):.0%}, 1: {np.mean((A >= own).sum(1) == 1):.0%}]")
        # between-seed reproducibility of the unions of cores and paddings (primary threshold)
        g1 = g[g.thr.astype(str) == "0.1"]
        for meth, gm in g1.groupby("method"):
            uc = [set().union(*sets_of(r.cores)) for r in gm.itertuples()]
            up = [set().union(*sets_of(r.paddings)) for r in gm.itertuples()]
            jc = np.mean([jac(x, z) for x, z in itertools.combinations(uc, 2) if jac(x, z) is not None])
            jp = np.mean([jac(x, z) for x, z in itertools.combinations(up, 2) if jac(x, z) is not None])
            print(f"   between-seed Jaccard, {meth:13s}: union of cores {jc:.2f} (size {np.mean([len(u) for u in uc]):.1f}), "
                  f"union of paddings {jp:.2f} (size {np.mean([len(u) for u in up]):.1f})")


XCODE = dict(diabetes=1, preterm=3)
SLAB = 32.0


def crossover(s, v=SLAB):
    """|z| where the equal-weight Gaussian spike (s.d. s) and slab (s.d. v) densities cross."""
    return float(s * v * np.sqrt(2 * np.log(v / s) / (v ** 2 - s ** 2)))


def semi_labels(X, dataset, rep, S=5, signal_var=4.0):
    """Sec. 50.43: logistic labels with S planted effects on the real X (standardised). Returns y, effect columns, b."""
    rng = np.random.default_rng((XCODE[dataset], 50043, rep))
    ok = np.flatnonzero(X.std(0) > 0)
    eff = np.sort(rng.choice(ok, S, replace=False))
    b = rng.normal(0.0, 1.0, S)
    eta = X[:, eff] @ b
    c = np.sqrt(signal_var / eta.var())
    b, eta = b * c, eta * c
    y = (rng.random(X.shape[0]) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
    return y, eff, b


def semi_reg_labels(X, dataset, rep, S=5, signal_var=4.0, noise_var=1.0):
    """Sec. 50.53: Gaussian labels with the same S planted effects and coefficients as semi_labels (signal variance 4),
    plus noise N(0, noise_var) (PVE 0.8) from default_rng((code, 50053, rep)); returned standardised (y / sd(y), centred)."""
    _, eff, b = semi_labels(X, dataset, rep, S, signal_var)
    y = X[:, eff] @ b + np.random.default_rng((XCODE[dataset], 50053, rep)).normal(0.0, np.sqrt(noise_var), X.shape[0])
    return (y - y.mean()) / y.std(), eff, b


def count_mode(a):
    import d_select as ds
    from d_select import real_data
    from sklearn.preprocessing import StandardScaler
    df, y_real, _ = real_data(a.dataset)
    X = np.nan_to_num(StandardScaler().fit_transform(df.values.astype(float)))
    n, p = X.shape
    R = np.nan_to_num(np.corrcoef(X, rowvar=False)) if a.labels in ("semi", "semireg") else None
    spec = argparse.Namespace(prior=a.prior, var_spike=a.var_spike, var_slab=a.var_slab, t_df=3.0, t_scale=1.0,
                              t_eb="none", supports_coeff=a.supports_coeff)
    slab = a.var_slab or SLAB
    thr = crossover(a.var_spike, slab)
    if a.prior == "ssl":                                # sec. 50.48: built as 'ss', then replaced by the SSL prior
        from src.wrappers.ssl_prior import SSLPrior
        spec.prior, spec.ssl = "ss", dict(lam0=a.ssl_lam0, lam1=a.ssl_lam1, eps_rel=a.ssl_eps_rel)
        thr = SSLPrior(p, a.ssl_lam0, a.ssl_lam1, D / p, a.ssl_eps_rel).crossover()
    if a.prior == "mom":                                # sec. 50.53: built as 'ss', then replaced by the MOM prior
        from src.wrappers.nonlocal_prior import MOMSpikeSlabPrior
        spec.prior, spec.mom = "ss", dict(s=a.var_spike, tau=a.mom_tau)
        thr = MOMSpikeSlabPrior(p, a.var_spike, a.mom_tau, D / p).crossover()
    task = "regression" if a.labels == "semireg" else "classification"
    if a.prior == "adopted":                            # sec. 50.53: the adopted regression default (learned shared
        if task != "regression":                        # ratio, sigma = sd(y) = 1 on the standardised y; sec. 50.29)
            raise SystemExit("--prior adopted: regression (--labels semireg) only")
        spec.prior = "mc"
        spec.latent_opts = dict(width="ratio", noise="fixed", shared=True)
    rows, mus = [], {}
    for seed in a.seeds:
        if a.labels == "semi":
            y, eff, b = semi_labels(X, a.dataset, seed)
        elif a.labels == "semireg":
            y, eff, b = semi_reg_labels(X, a.dataset, seed)
        else:
            y, eff, b = y_real, np.array([], int), np.array([])
        spec.init_mu = (np.random.default_rng((seed, 50053)).normal(0.0, a.init_sd, (K, p)) if a.init_sd else None)
        raw, _, elbo, secs = ds.fit_arm(X, y, task, "F3J", D, seed, K, M, a.n_iter, spec)
        w = ds.LAST_WRAPPER
        mu = np.asarray(w.mu_, float); al = np.asarray(w.alpha_, float); al = al / al.sum()
        mus[f"seed{seed}"] = mu
        if a.prior == "adopted":                        # per-component learned spike s.d. (slab 32 sigma, sigma = 1)
            thr_k = np.array([crossover(sk, SLAB) for sk in w.latent_["spike"]])
            thr = float(np.median(thr_k))
            cnt = (np.abs(mu) >= thr_k[:, None]).sum(1)
        else:
            thr_k = np.full(mu.shape[0], thr)
            cnt = (np.abs(mu) >= thr).sum(1)
        found = []
        outs = [np.flatnonzero(np.abs(mu[k]) >= thr_k[k]) for k in range(mu.shape[0])]
        for out_k in outs:
            found.append(int(sum(any(abs(R[e, j]) >= 0.9 for j in out_k) for e in eff)) if len(eff) else 0)
        found_union = int(sum(any(abs(R[e, j]) >= 0.9 for o in outs for j in o) for e in eff)) if len(eff) else 0
        union_direct = len(set(int(j) for o in outs for j in o))
        pad = np.clip(D - cnt, 0, D) / D                  # sec. 50.47: share of the top-D list inside the spike
        rows.append(dict(dataset=a.dataset, labels=a.labels, prior=a.prior, var_spike=a.var_spike, crossover=thr,
                         supports=int(round(100 * (a.supports_coeff or 1.0))), var_slab=slab,
                         ssl_lam0=a.ssl_lam0 if a.prior == "ssl" else np.nan,
                         ssl_lam1=a.ssl_lam1 if a.prior == "ssl" else np.nan,
                         padding_share=float(np.median(pad)), max_abs_mu=float(np.abs(mu).max()),
                         union_direct=union_direct, mom_tau=a.mom_tau if a.prior == "mom" else np.nan,
                         init_sd=a.init_sd if a.init_sd else np.nan,
                         seed=seed, n=n, p=p, median_count=float(np.median(cnt)), mean_count=float(cnt.mean()),
                         wmean_count=float((al * cnt).sum()), share0=float(np.mean(cnt == 0)),
                         share1=float(np.mean(cnt == 1)), share2plus=float(np.mean(cnt >= 2)),
                         share3plus=float(np.mean(cnt >= 3)), max_count=int(cnt.max()),
                         counts=";".join(map(str, cnt)), alpha=";".join(f"{v:.4g}" for v in al),
                         planted=";".join(map(str, eff)), planted_b=";".join(f"{v:.4g}" for v in b),
                         planted_found_median=float(np.median(found)) if len(eff) else np.nan,
                         planted_found_max=int(max(found)) if len(eff) else np.nan,
                         planted_found_union=found_union if len(eff) else np.nan,
                         top_abs_mu=float(np.abs(mu).max()), elbo=elbo, fit_seconds=secs))
        print(f"  {a.dataset} {a.labels} {a.prior} spike {a.var_spike} seed {seed}: count median {np.median(cnt):.1f} "
              f"mean {cnt.mean():.2f} max {cnt.max()}"
              + (f" planted found median {np.median(found):.1f} union {found_union}" if len(eff) else "")
              + f" ({secs:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
        np.savez_compressed(a.out.replace(".csv", ".npz"), **mus)


def count_analyze(a):
    """Sec. 50.43 readings (fixed before the run; COMPARISON_PLAN sec. 50.43). Statistic: per fit the median over the
    12 components of the count outside the spike; per cell the median over fits (real: 5 seeds; semi: 10 replicates).
      PRIOR_d        at spike 0.03 (the adopted default): max(exact, ss) - mc >= 2 on the semi labels of X_d AND on the
                     real labels of d
      RIDGE_d        shipped prior (mc), real labels of d: count(spike 0.01) - count(spike 0.1) >= 1
      INFORMATION_d  at spike 0.03: every prior >= 3 on the semi labels of X_d, and every prior <= 1.5 on the real labels
    More than one can hold; none -> the logistic likelihood itself (next: the 0/1-regression contrast)."""
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(a.dir, "CC_*.csv")) if os.path.getsize(f) > 0],
                  ignore_index=True)
    cell = d.groupby(["dataset", "labels", "prior", "var_spike"])
    tab = cell.agg(fits=("seed", "size"), count=("median_count", "median"), mean_count=("mean_count", "mean"),
                   share0=("share0", "mean"), share1=("share1", "mean"), share2plus=("share2plus", "mean"),
                   share3plus=("share3plus", "mean"), max_count=("max_count", "median"),
                   found_median=("planted_found_median", "median"), found_union=("planted_found_union", "mean"),
                   top_mu=("top_abs_mu", "median"), secs=("fit_seconds", "median")).reset_index()
    print(tab.round(3).to_string(index=False))
    c = {(r.dataset, r.labels, r.prior, r.var_spike): r["count"] for _, r in tab.iterrows()}
    g = lambda *k: c.get(k, np.nan)
    for ds_ in sorted(d.dataset.unique()):
        alt = lambda lab: np.nanmax([g(ds_, lab, "exact", 0.03), g(ds_, lab, "ss", 0.03)]) - g(ds_, lab, "mc", 0.03)
        prior = alt("semi") >= 2 and alt("real") >= 2
        ridge = g(ds_, "real", "mc", 0.01) - g(ds_, "real", "mc", 0.1) >= 1
        info = (all(g(ds_, "semi", pr, 0.03) >= 3 for pr in ("mc", "exact", "ss"))
                and all(g(ds_, "real", pr, 0.03) <= 1.5 for pr in ("mc", "exact", "ss")))
        print(f"\n  {ds_}: PRIOR {'holds' if prior else 'no'} (alt - shipped at 0.03: semi {alt('semi'):+.1f}, real "
              f"{alt('real'):+.1f}); RIDGE {'holds' if ridge else 'no'} (shipped, real: 0.01 {g(ds_, 'real', 'mc', 0.01)} "
              f"vs 0.1 {g(ds_, 'real', 'mc', 0.1)}); INFORMATION {'holds' if info else 'no'} (semi at 0.03: "
              + ", ".join(f"{pr} {g(ds_, 'semi', pr, 0.03)}" for pr in ("mc", "exact", "ss")) + "; real: "
              + ", ".join(f"{pr} {g(ds_, 'real', pr, 0.03)}" for pr in ("mc", "exact", "ss")) + ")"
              + ("  -> none: the logistic likelihood itself" if not (prior or ridge or info) else ""))


def supports_analyze(a):
    """Sec. 50.45 readings (fixed before the run; COMPARISON_PLAN sec. 50.45). Shipped prior, spike 0.03; supports 100
    (CC_*_mc_0.03) vs 1 000 vs 10 000 (CS_*). Statistic: share of components with >= 2 coefficients outside the spike,
    pooled over the cell's fits.
      CONFIRMED      share >= 0.25 at 10 000 supports on diabetes, real AND semi labels (pair coverage 19), and the share
                     rises with the supports (100 < 1 000 < 10 000) on both datasets (real and semi pooled)
      NOT CONFIRMED  share <= 0.02 at 10 000 supports on both datasets (real and semi pooled)
      otherwise      PARTIAL"""
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    fs = glob.glob(os.path.join(a.dir, "CC_*_mc_0.03.csv")) + glob.glob(os.path.join(a.dir, "CS_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs if os.path.getsize(f) > 0], ignore_index=True)
    if "supports" not in d:
        d["supports"] = 100
    d["supports"] = d["supports"].fillna(100).astype(int)
    tab = d.groupby(["dataset", "labels", "supports"]).agg(
        fits=("seed", "size"), count=("median_count", "median"), mean_count=("mean_count", "mean"),
        share2plus=("share2plus", "mean"), share3plus=("share3plus", "mean"), max_count=("max_count", "max"),
        found_union=("planted_found_union", "mean"), top_mu=("top_abs_mu", "median"),
        secs=("fit_seconds", "median")).reset_index()
    print(tab.round(3).to_string(index=False))
    sh = {(r.dataset, r.labels, r.supports): r.share2plus for _, r in tab.iterrows()}
    pooled = d.groupby(["dataset", "supports"]).share2plus.mean()
    conf_a = all(sh.get(("diabetes", lab, 10000), 0) >= 0.25 for lab in ("real", "semi"))
    mono = all(pooled.get((ds_, 100), np.nan) < pooled.get((ds_, 1000), np.nan) < pooled.get((ds_, 10000), np.nan)
               for ds_ in ("diabetes", "preterm"))
    notc = all(pooled.get((ds_, 10000), 1) <= 0.02 for ds_ in ("diabetes", "preterm"))
    print("\n  pooled share with >= 2 by supports: " + "; ".join(
        f"{ds_} " + " / ".join(f"{pooled.get((ds_, s_), np.nan):.3f}" for s_ in (100, 1000, 10000))
        for ds_ in ("diabetes", "preterm")))
    print(f"  -> {'CONFIRMED' if (conf_a and mono) else ('NOT CONFIRMED' if notc else 'PARTIAL')}"
          f" (diabetes >= 0.25 at 10 000 on real and semi: {conf_a}; rises with supports on both: {mono})")


def battery(d):
    """Sec. 50.47: the table's columns per cell (median over fits unless noted)."""
    if "var_slab" not in d:
        d["var_slab"] = SLAB
    d["var_slab"] = d["var_slab"].fillna(SLAB)
    if "padding_share" not in d:
        d["padding_share"] = np.nan
    d["padding_share"] = d["padding_share"].fillna(
        d["counts"].map(lambda c: float(np.median(np.clip(D - np.array(str(c).split(";"), int), 0, D) / D))))
    for c in ("ssl_lam0", "ssl_lam1"):
        if c not in d:
            d[c] = np.nan
        d[c] = d[c].fillna(-1)
    return d.groupby(["dataset", "labels", "prior", "var_spike", "var_slab", "ssl_lam0", "ssl_lam1"]).agg(
        fits=("seed", "size"), R1_count=("median_count", "median"), R1_share2=("share2plus", "mean"),
        R2_padding=("padding_share", "median"), R3_max_mu=("top_abs_mu", "median"),
        found_union=("planted_found_union", "mean"), secs=("fit_seconds", "median")).reset_index()


def slab_analyze(a):
    """Sec. 50.47 readings (fixed before the run; COMPARISON_PLAN sec. 50.47). Per prior (exact, ss) and spike, against
    slab 32 at the same spike (the sec. 50.43 CC runs):
      PASSES  at slab 3 or 1: median max|mu| <= 5 on the real labels of both datasets, while the median count (R1) stays
              >= min(count at slab 32, D) - 1 (capacity protected up to D, not beyond: a fall from a non-sparse count to
              about D is not a loss) and the semi-synthetic planted union falls by at most 0.5 (each dataset)
      FAILS   otherwise.  The shipped prior (mc) is descriptive (no runaway at slab 32)."""
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    fs = glob.glob(os.path.join(a.dir, "CC_*.csv")) + glob.glob(os.path.join(a.dir, "CE_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs if os.path.getsize(f) > 0], ignore_index=True)
    if "supports" in d:
        d = d[d["supports"].fillna(100) == 100]
    t = battery(d)
    keep = t[(t.var_spike.isin([0.01, 0.03]))]
    print(keep.round(3).to_string(index=False))
    for pr in ("exact", "ss"):
        for sp in (0.03, 0.01):
            if pr == "ss" and sp == 0.01:
                continue
            base = {(r.dataset, r.labels): r for _, r in t[(t.prior == pr) & (t.var_spike == sp) & (t.var_slab == SLAB)].iterrows()}
            res = []
            for sl in (3.0, 1.0):
                c = {(r.dataset, r.labels): r for _, r in t[(t.prior == pr) & (t.var_spike == sp) & (t.var_slab == sl)].iterrows()}
                if not c or not base:
                    continue
                ok = all(c[(ds_, "real")].R3_max_mu <= 5 for ds_ in ("diabetes", "preterm") if (ds_, "real") in c)
                ok &= all(c[k].R1_count >= min(base[k].R1_count, D) - 1 for k in c if k in base)
                ok &= all(c[(ds_, "semi")].found_union >= base[(ds_, "semi")].found_union - 0.5
                          for ds_ in ("diabetes", "preterm") if (ds_, "semi") in c and (ds_, "semi") in base)
                res.append((sl, ok))
            if res:
                print(f"  {pr} spike {sp}: " + ", ".join(f"slab {sl:g} {'passes' if ok else 'fails'}" for sl, ok in res)
                      + f" -> {'PASSES' if any(ok for _, ok in res) else 'FAILS'}")


def scorecard(t, ref):
    """Sec. 50.48: the table's columns as pass / fail per setting (cells of battery() grouped over dataset and labels).
    R1 share of components with >= 2 outside the spike >= 0.25, R2 median padding share <= 0.5, R3 median max|mu| <= 5,
    each on the real labels of both datasets; Q semi-synthetic planted union >= the reference's - 0.5 on both datasets."""
    out = []
    keys = ["prior", "var_spike", "var_slab", "ssl_lam0", "ssl_lam1"]
    for k, g in t.groupby(keys):
        r = {(x.dataset, x.labels): x for _, x in g.iterrows()}
        real = [r[(ds_, "real")] for ds_ in ("diabetes", "preterm") if (ds_, "real") in r]
        semi = {ds_: r[(ds_, "semi")] for ds_ in ("diabetes", "preterm") if (ds_, "semi") in r}
        full = len(real) == 2 and len(semi) == 2
        R1 = full and all(x.R1_share2 >= 0.25 for x in real)
        R2 = full and all(x.R2_padding <= 0.5 for x in real)
        R3 = full and all(x.R3_max_mu <= 5 for x in real)
        Q = full and all(semi[ds_].found_union >= ref.get(ds_, np.inf) - 0.5 for ds_ in semi)
        out.append(dict(zip(keys, k), complete=full, R1=R1, R2=R2, R3=R3, Q=Q, all_four=R1 and R2 and R3 and Q))
    return pd.DataFrame(out)


def ssl_analyze(a):
    """Sec. 50.48 readings (fixed before the run; COMPARISON_PLAN sec. 50.48). The SSL settings (CL_*) through the battery
    and the scorecard; reference for Q = the shipped prior at spike 0.03, slab 32 (CC_*_mc_0.03).
      D PASSES  if some (lam0, lam1) passes all four columns (R1, R2, R3, Q); otherwise report which columns fail."""
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    fs = glob.glob(os.path.join(a.dir, "CC_*_mc_0.03.csv")) + glob.glob(os.path.join(a.dir, "CL_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs if os.path.getsize(f) > 0], ignore_index=True)
    if "supports" in d:
        d = d[d["supports"].fillna(100) == 100]
    t = battery(d)
    print(t.round(3).to_string(index=False))
    sh = t[(t.prior == "mc") & (t.labels == "semi")]
    ref = {r.dataset: r.found_union for _, r in sh.iterrows()}
    sc = scorecard(t, ref)
    print(sc.to_string(index=False))
    ssl = sc[sc.prior == "ssl"]
    print(f"\n  -> D {'PASSES' if ssl.all_four.any() else 'does not pass'}"
          + (f" (settings passing all four: {ssl[ssl.all_four][['ssl_lam0', 'ssl_lam1']].values.tolist()})"
             if ssl.all_four.any() else ""))


def union_stats(d, folder):
    """Sec. 50.51: per fit, the number of features outside the spike in at least one component (from the saved means).
    Returned as a Series aligned on d's index (not by position: the files are visited in sorted order)."""
    out = pd.Series(np.nan, index=d.index)
    for f, g in d.groupby("_file"):
        z = np.load(os.path.join(folder, f.replace(".csv", ".npz")))
        for i, r in g.iterrows():
            mu = z[f"seed{int(r.seed)}"]
            out[i] = len(np.flatnonzero((np.abs(mu) >= r.crossover).any(0)))
    return out


def sweep_analyze(a):
    """Sec. 50.51 readings (fixed before the run; COMPARISON_PLAN sec. 50.51). Per-coordinate priors (ss, ssl): all settings
    run so far (CE ss, CL, CW) through the battery and the sec. 50.48 scorecard (Q reference: shipped prior, spike 0.03).
    Eligible = passes all four columns AND the semi-synthetic union of components covers <= 25 % of p on both datasets.
    Chosen per family = the eligible setting with the highest mean planted found (semi, both datasets); within 0.2 of it,
    the one with the smaller mean union (sparser). Plateau (descriptive): eligible settings within 0.3 of the chosen."""
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    fs = (glob.glob(os.path.join(a.dir, "CC_*_mc_0.03.csv")) + glob.glob(os.path.join(a.dir, "CE_*_ss_*.csv"))
          + glob.glob(os.path.join(a.dir, "CL_*.csv")) + glob.glob(os.path.join(a.dir, "CW_*.csv")))
    parts = []
    for f in fs:
        if os.path.getsize(f) > 0:
            x = pd.read_csv(f); x["_file"] = os.path.basename(f); parts.append(x)
    d = pd.concat(parts, ignore_index=True)
    if "supports" in d:
        d = d[d["supports"].fillna(100) == 100]
    d["union"] = union_stats(d, a.dir)
    t = battery(d)
    u = d.assign(ssl_lam0=d.get("ssl_lam0", np.nan), ssl_lam1=d.get("ssl_lam1", np.nan))
    for c in ("ssl_lam0", "ssl_lam1"):
        u[c] = u[c].fillna(-1)
    u["var_slab"] = u["var_slab"].fillna(SLAB)
    keys = ["dataset", "labels", "prior", "var_spike", "var_slab", "ssl_lam0", "ssl_lam1"]
    t = t.merge(u.groupby(keys).union.mean().reset_index(), on=keys)
    t["chance"] = np.where(t.labels == "semi", 5 * t.union / np.where(t.dataset == "diabetes", 220, 487), np.nan)
    print(t.round(3).to_string(index=False))
    ref = {r.dataset: r.found_union for _, r in t[(t.prior == "mc") & (t.labels == "semi")].iterrows()}
    sc = scorecard(t, ref)
    semi = t[t.labels == "semi"].copy()
    semi["p"] = np.where(semi.dataset == "diabetes", 220, 487)
    sk = ["prior", "var_spike", "var_slab", "ssl_lam0", "ssl_lam1"]
    agg = semi.groupby(sk).apply(lambda g: pd.Series(dict(found=g.found_union.mean(), union=g.union.mean(),
                                                          is_sparse=bool((g.union <= 0.25 * g.p).all() and len(g) == 2)))).reset_index()
    sc = sc.merge(agg, on=sk, how="left")
    sc["eligible"] = sc["all_four"] & sc["is_sparse"].fillna(False).astype(bool)
    print(sc.round(3).to_string(index=False))
    for fam in ("ss", "ssl"):
        e = sc[(sc.prior == fam) & sc.eligible]
        if e.empty:
            print(f"  -> {fam}: no eligible setting"); continue
        best = e.found.max()
        cand = e[e.found >= best - 0.2].sort_values("union").iloc[0]
        plateau = e[e.found >= cand.found - 0.3]
        lab = (f"lam0 {cand.ssl_lam0:g}, lam1 {cand.ssl_lam1:g}" if fam == "ssl" else
               f"spike {cand.var_spike:g}, slab {cand.var_slab:g}")
        print(f"  -> {fam}: chosen {lab} (planted {cand.found:.2f}, union {cand.union:.1f}); plateau: "
              + "; ".join((f"{r.ssl_lam0:g}/{r.ssl_lam1:g}" if fam == "ssl" else f"{r.var_spike:g}/{r.var_slab:g}")
                          + f" ({r.found:.2f})" for _, r in plateau.iterrows()))


def _method_label(r):
    pr = r["prior"]
    if pr == "ssl":
        return f"SSL {r['ssl_lam0']:g}/{r['ssl_lam1']:g}"
    if pr == "ss":
        return f"ss {r['var_spike']:g}/slab {r['var_slab']:g}"
    if pr == "mom":
        return f"MOM tau {r['mom_tau']:g}" + (" small start" if not pd.isna(r.get("init_sd", np.nan)) else "")
    if pr == "mc":
        return f"shipped {r['var_spike']:g}"
    if pr == "adopted":
        return "adopted regression default"
    return pr


def shootout_analyze(a):
    """Sec. 50.53 readings (fixed before the run; COMPARISON_PLAN sec. 50.53). Per task (classification: real + semi labels;
    regression: semireg labels), per method:
      eligible = R1 share of solutions with >= 2 selected >= 0.25, R2 median padding share <= 0.5, R3 median max|coef| <= 5
                 (classification: on the real labels of both datasets; regression: on the semireg labels), and the
                 semi-synthetic union <= 25 % of p on both datasets
      frontier = eligible methods not dominated in (mean planted found up, mean union down; strictly better in one)
      propagate = the frontier (an external reference on it propagates its family as a GEMSS implementation)"""
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    t, r = shootout_tables([(a.dir, pat) for pat in SHOOTOUT_PATS])
    print(t.round(3).to_string(index=False))
    print(r.round(2).sort_values(["task", "eligible", "found"], ascending=[True, False, False]).to_string(index=False))
    for task, g in r.groupby("task"):
        fr = g[g.frontier].sort_values("union")
        print(f"\n  -> {task}: propagate " + ("; ".join(f"{x.method} (planted {x.found:.2f}, union {x.union:.1f})"
                                                       for _, x in fr.iterrows()) or "nothing eligible"))


SHOOTOUT_PATS = ["CC_*_mc_0.03.csv", "CE_*_ss_0.03_slab1.csv", "CL_*_l0141.4_l11.csv", "CW_*_ssl_l0141.4_l12.csv",
                 "SH_*.csv"]


def shootout_tables(sources):
    """The sec. 50.53 table (t: per task, method, dataset, labels) and scorecard with frontier (r), from the csv files
    matching each (folder, pattern) in sources. Split out of shootout_analyze for sec. 50.68 (same computations)."""
    parts = []
    for folder, pat in sources:
        for f in sorted(glob.glob(os.path.join(folder, pat))):
            if os.path.getsize(f) > 0:
                x = pd.read_csv(f); x["_file"] = os.path.abspath(f); parts.append(x)
    d = pd.concat(parts, ignore_index=True)
    for c in ("ssl_lam0", "ssl_lam1", "mom_tau", "init_sd", "var_slab", "union_direct", "padding_share", "max_abs_mu"):
        if c not in d:
            d[c] = np.nan
    if "supports" in d:
        d = d[d["supports"].fillna(100) == 100]
    d["var_slab"] = d["var_slab"].fillna(SLAB)
    miss = d.union_direct.isna()
    if miss.any():
        d.loc[miss, "union_direct"] = union_stats(d[miss], "")   # _file holds absolute paths
    d["padding_share"] = d["padding_share"].fillna(
        d["counts"].map(lambda c: float(np.median(np.clip(D - np.array(str(c).split(";"), int), 0, D) / D))))
    d["max_coef"] = d["max_abs_mu"].fillna(d["top_abs_mu"])
    d["method"] = d.apply(_method_label, axis=1)
    d["task"] = np.where(d.labels == "semireg", "regression", "classification")
    t = d.groupby(["task", "method", "dataset", "labels"]).agg(
        fits=("seed", "size"), R1_share2=("share2plus", "mean"), count=("median_count", "median"),
        R2_padding=("padding_share", "median"), R3_max=("max_coef", "median"), union=("union_direct", "mean"),
        found=("planted_found_union", "mean"), p=("p", "first"), secs=("fit_seconds", "median")).reset_index()
    t["chance"] = np.where(t.labels != "real", 5 * t.union / t.p, np.nan)
    res = []
    for (task, m), g in t.groupby(["task", "method"]):
        lab_q = "semireg" if task == "regression" else "real"
        lab_s = "semireg" if task == "regression" else "semi"
        q = g[g.labels == lab_q]; sm = g[g.labels == lab_s]
        full = len(q) == 2 and len(sm) == 2
        e = dict(task=task, method=m, complete=full,
                 R1=full and bool((q.R1_share2 >= 0.25).all()), R2=full and bool((q.R2_padding <= 0.5).all()),
                 R3=full and bool((q.R3_max <= 5).all()), sparse=full and bool((sm.union <= 0.25 * sm.p).all()),
                 found=sm.found.mean() if full else np.nan, union=sm.union.mean() if full else np.nan)
        e["eligible"] = e["R1"] and e["R2"] and e["R3"] and e["sparse"]
        res.append(e)
    r = pd.DataFrame(res)
    r["frontier"] = False
    for task, g in r[r.eligible].groupby("task"):
        for i, x in g.iterrows():
            dom = ((g.found >= x.found) & (g.union <= x.union) & ((g.found > x.found) | (g.union < x.union))).any()
            r.loc[i, "frontier"] = not dom
    return t, r


PM_REF = dict(classification=("shipped 0.03", "semi"), regression=("adopted regression default", "semireg"))


def pm_analyze(a):
    """Sec. 50.68 readings (fixed before the run; COMPARISON_PLAN sec. 50.68). GEMSS-pm entries (PM_*.csv in --dir) added to
    the sec. 50.53 shootout (files in --ref-dir), per task:
      eligible = the sec. 50.53 rule (shootout_tables)
      Q        = planted found >= the reference's - 0.5 on each dataset (classification: shipped prior 0.03; regression:
                 the adopted regression default)
      PASS     in a task if some tau (K 12; regression sigma = 1) is eligible and meets Q
      placement: the frontier recomputed with the GEMSS-pm entries; (found, union) against every entry.
    Descriptive: K 1, oracle sigma (regression), and the readout restricted to components with weight >= 0.01."""
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    t, r = shootout_tables([(a.ref_dir, pat) for pat in SHOOTOUT_PATS] + [(a.dir, "PM_*.csv")])
    print(t.round(3).to_string(index=False))
    print()
    print(r.round(2).sort_values(["task", "eligible", "found"], ascending=[True, False, False]).to_string(index=False))
    verdict = {}
    for task, g in r.groupby("task"):
        ref_m, lab_s = PM_REF[task]
        ref = t[(t.task == task) & (t.method == ref_m) & (t.labels == lab_s)].set_index("dataset").found
        print(f"\n== {task}: Q reference {ref_m}: " + ", ".join(f"{k} {v:.2f}" for k, v in ref.items()))
        ok_any = False
        for _, x in g[g.method.str.startswith("gemsspm")].iterrows():
            tt = t[(t.task == task) & (t.method == x.method) & (t.labels == lab_s)].set_index("dataset").found
            q = bool(len(tt) == 2 and all(tt[ds_] >= ref[ds_] - 0.5 for ds_ in ref.index))
            primary = "_K12_" in x.method and "oracle" not in x.method
            ok_any |= primary and x.eligible and q
            print(f"  {x.method:28s} {'primary' if primary else 'descriptive':11s} eligible {str(x.eligible):5s} "
                  f"(R1 {x.R1}, R2 {x.R2}, R3 {x.R3}, sparse {x["sparse"]}) Q {str(q):5s} found {x.found:.2f} union "
                  f"{x.union:.1f} frontier {x.frontier}")
        verdict[task] = ok_any
        fr = g[g.frontier].sort_values("union")
        print(f"  frontier: " + "; ".join(f"{x.method} ({x.found:.2f}, {x.union:.1f})" for _, x in fr.iterrows()))
    print("\nSUMMARY " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in verdict.items()))
    # descriptive: the readout restricted to components with weight >= 0.01, and the weights themselves
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.dir, "PM_*.csv"))) if os.path.getsize(f) > 0],
                  ignore_index=True)
    if "union_w01" in d:
        print("\nweight >= 0.01 readout (descriptive):")
        print(d.groupby(["prior", "dataset", "labels"]).agg(
            fits=("seed", "size"), n_comp_w01=("n_comp_w01", "mean"), share2_w01=("share2_w01", "mean"),
            union=("union_direct", "mean"), union_w01=("union_w01", "mean"), found=("planted_found_union", "mean"),
            found_w01=("found_w01", "mean"), omega=("omega_mean", "mean"), max_alpha_mu=("max_alpha_mu", "median"),
            secs=("fit_seconds", "median")).round(3).to_string())


def pmnoise_analyze(a):
    """Sec. 50.70 readings (fixed before the run; COMPARISON_PLAN sec. 50.70). Regression, tau 1. Per noise arm (learn,
    lasso), with the sec. 50.69 entries (PM_* in --dir2) and the shootout (--ref-dir) for context:
      1 K 12 eligible (sec. 50.53 rule)      2 K 1 not dominated in (found, union) by sparsevb or SuSiE
      3 K 12 found > K 1 found               4 median sigma_hat / sigma_true in [0.67, 1.5] on each dataset (K 12)
    PASS if an arm meets all four; choice: higher K 12 found, within 0.1 the learned arm."""
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    src = [(a.ref_dir, pat) for pat in SHOOTOUT_PATS] + [(a.dir, "PM_*.csv")] + ([(a.dir2, "PM_*.csv")] if a.dir2 else [])
    t, r = shootout_tables(src)
    t, r = t[t.task == "regression"], r[r.task == "regression"]
    print(t.round(3).to_string(index=False)); print()
    print(r.round(2).sort_values(["eligible", "found"], ascending=[False, False]).to_string(index=False))
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.dir, "PM_*.csv"))) if os.path.getsize(f) > 0],
                  ignore_index=True)
    d["ratio"] = d.sigma_hat / d.sigma_true
    print("\nsigma_hat / sigma_true (median, min, max) and sigma_true median:")
    print(d.groupby(["prior", "dataset"]).agg(ratio_med=("ratio", "median"), ratio_min=("ratio", "min"),
                                               ratio_max=("ratio", "max"), sigma_true=("sigma_true", "median"),
                                               sigma_hat=("sigma_hat", "median")).round(3).to_string())
    R = r.set_index("method")
    refs = [R.loc[m] for m in ("sparsevb", "susie") if m in R.index]
    passed = {}
    for arm in ("learn", "lasso"):
        k12, k1 = f"gemsspm_K12_tau1_{arm}", f"gemsspm_K1_tau1_{arm}"
        if k12 not in R.index or k1 not in R.index:
            print(f"  {arm}: incomplete"); continue
        c1 = bool(R.loc[k12].eligible)
        x = R.loc[k1]
        c2 = not any((q.found >= x.found) and (q.union <= x.union) and ((q.found > x.found) or (q.union < x.union))
                     for q in refs)
        c3 = bool(R.loc[k12].found > x.found)
        rr = d[d.prior == k12].groupby("dataset").ratio.median()
        c4 = bool(len(rr) == 2 and ((rr >= 0.67) & (rr <= 1.5)).all())
        ok = c1 and c2 and c3 and c4
        if ok:
            passed[arm] = float(R.loc[k12].found)
        print(f"  {arm}: 1 K12 eligible {c1}; 2 K1 ({x.found:.2f}, {x.union:.1f}) not dominated {c2}; 3 K12 "
              f"{R.loc[k12].found:.2f} > K1 {x.found:.2f} {c3}; 4 sigma ratio " + ", ".join(f"{k} {v:.2f}" for k, v in rr.items())
              + f" {c4} -> {'PASS' if ok else 'FAIL'}")
    if passed:
        best = max(passed, key=passed.get)
        if "learn" in passed and passed["learn"] >= passed[best] - 0.1:
            best = "learn"
        print(f"\nSUMMARY PASS; chosen arm: {best}")
    else:
        print("\nSUMMARY FAIL")
    if "union_w01" in d:
        print("\nweight >= 0.01 readout (descriptive):")
        print(d.groupby(["prior", "dataset"]).agg(
            n_comp_w01=("n_comp_w01", "mean"), union=("union_direct", "mean"), union_w01=("union_w01", "mean"),
            found=("planted_found_union", "mean"), found_w01=("found_w01", "mean"),
            secs=("fit_seconds", "median")).round(3).to_string())


def recycle_analyze(a):
    """Sec. 50.72 readings (fixed before the run; COMPARISON_PLAN sec. 50.72). Recycled GEMSS-pm (PM_*_rec.csv in --dir)
    with the shootout (--ref-dir) and the earlier GEMSS-pm files (--dir2: sec. 50.69 battery_pm, --dir3: sec. 50.71
    battery_pm_noise) for context:
      1 regression (semireg, learned noise, K 12): mean union <= 6.5 and mean planted found >= 3.8 (20 fits)
      2 classification (K 12, tau 1): eligible (sec. 50.53 rule) and not dominated in (found, union) by the unchanged
        K 12 tau 1 entry
    PASS if both. Reported: accepted recycles, objective change, drops, planted effects lost in the drop, reproduction
    of the earlier entries by the unchanged refit."""
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    src = ([(a.ref_dir, pat) for pat in SHOOTOUT_PATS] + [(a.dir, "PM_*_rec.csv"), (a.dir2, "PM_*_K12_tau1.csv"),
           (a.dir3, "PM_*_K1*_tau1_learn.csv")])
    t, r = shootout_tables(src)
    print(t[t.method.str.startswith("gemsspm")].round(3).to_string(index=False)); print()
    print(r.round(2).sort_values(["task", "eligible", "found"], ascending=[True, False, False]).to_string(index=False))
    R = r.set_index(["task", "method"])
    ok = {}
    k = ("regression", "gemsspm_K12_tau1_learn_rec")
    if k in R.index:
        x = R.loc[k]
        ok["1_regression"] = bool(x.complete and x.union <= 6.5 and x.found >= 3.8)
        print(f"\n1 regression: union {x.union:.2f} (<= 6.5), found {x.found:.2f} (>= 3.8) -> "
              f"{'pass' if ok['1_regression'] else 'FAIL'}")
    k, k0 = ("classification", "gemsspm_K12_tau1_rec"), ("classification", "gemsspm_K12_tau1")
    if k in R.index and k0 in R.index:
        x, x0 = R.loc[k], R.loc[k0]
        dom = (x0.found >= x.found) and (x0.union <= x.union) and ((x0.found > x.found) or (x0.union < x.union))
        ok["2_classification"] = bool(x.eligible and not dom)
        print(f"2 classification: eligible {x.eligible} (R1 {x.R1}, R2 {x.R2}, R3 {x.R3}, sparse {x['sparse']}); "
              f"({x.found:.2f}, {x.union:.1f}) vs unchanged ({x0.found:.2f}, {x0.union:.1f}) dominated {dom} -> "
              f"{'pass' if ok['2_classification'] else 'FAIL'}")
    print("SUMMARY", "PASS" if len(ok) == 2 and all(ok.values()) else "FAIL", ok)
    for task, g in r[r.frontier].groupby("task"):
        print(f"  frontier {task}: " + "; ".join(f"{q.method} ({q.found:.2f}, {q.union:.1f})"
                                               for _, q in g.sort_values("union").iterrows()))
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.dir, "PM_*_rec.csv"))) if os.path.getsize(f) > 0],
                  ignore_index=True)
    d["obj_gain"] = d.rec_obj_predrop - d.base_obj
    d["any_acc"] = d.rec_accepted > 0
    d["lost"] = d.lost_in_drop.fillna("").astype(str).map(lambda z: len([u for u in z.split(";") if u and u != "nan"]))
    print("\nper dataset and labels (means; obj_gain = recycled before the drop minus unchanged, lower = better optimum):")
    print(d.groupby(["dataset", "labels"]).agg(
        fits=("seed", "size"), base_union=("base_union", "mean"), base_found=("base_found", "mean"),
        pre_union=("pre_union", "mean"), pre_found=("pre_found", "mean"), union=("union_direct", "mean"),
        found=("planted_found_union", "mean"), K_final=("components", "mean"), dropped=("n_dropped", "mean"),
        lost=("lost", "sum"), tests=("rec_tests", "mean"), accepted=("rec_accepted", "sum"),
        fits_acc=("any_acc", "sum"), small=("rec_acc_small", "sum"), large=("rec_acc_large", "sum"),
        resid=("rec_acc_resid", "sum"), obj_gain=("obj_gain", "mean"), obj_better=("obj_gain", lambda z: (z < 0).mean()),
        secs=("fit_seconds", "median")).round(3).to_string())
    one_live = d.base_weights.map(lambda z: sum(float(v) >= 0.01 for v in str(z).split(";")) == 1)
    print(f"accepted recycles in the fits whose unchanged run had one live component: "
          f"{int(d[one_live].rec_accepted.sum())} in {int(one_live.sum())} fits; elsewhere {int(d[~one_live].rec_accepted.sum())}"
          f" in {int((~one_live).sum())}")
    # reproduction of the earlier entries by the unchanged refit (same seed, same code path)
    prev = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.dir2, "PM_*_K12_tau1.csv")))
                      + sorted(glob.glob(os.path.join(a.dir3, "PM_*_K12_tau1_learn.csv")))], ignore_index=True)
    prev = prev[prev.labels.isin(["semi", "real"]) | prev.prior.str.endswith("_learn")]
    mm = d.merge(prev[["dataset", "labels", "seed", "union_direct", "planted_found_union"]],
                 on=["dataset", "labels", "seed"], suffixes=("", "_prev"))
    same = (mm.base_union == mm.union_direct_prev) & ((mm.base_found == mm.planted_found_union_prev)
                                                      | (mm.base_found.isna() & mm.planted_found_union_prev.isna()))
    print(f"unchanged refit reproduces the earlier entries (union and found): {int(same.sum())} of {len(mm)}")


def dup_analyze(a):
    """Sec. 50.77 rules (fixed before the run; COMPARISON_PLAN sec. 50.77). GEMSS-pm with the penalty on identical
    supports (PM_*_dup*.csv in --dir), per lambda:
      1 regression (semireg, learned noise, K 12): mean union <= 6.5 and mean planted found >= 3.8 (20 fits)
      2 classification (K 12, tau 1): eligible (sec. 50.53 rule) and not dominated in (found, union) by the unchanged
        K 12 tau 1 entry (--dir2)
    PASS if some lambda passes both (four values tried); the smallest passing lambda reported. Context: shootout
    (--ref-dir), unchanged regression (--dir3)."""
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    src = ([(a.ref_dir, pat) for pat in SHOOTOUT_PATS] + [(a.dir, "PM_*_dup*.csv"), (a.dir2, "PM_*_K12_tau1.csv"),
           (a.dir3, "PM_*_K12_tau1_learn.csv")])
    t, r = shootout_tables(src)
    print(t[t.method.str.startswith("gemsspm")].round(3).to_string(index=False)); print()
    print(r.round(2).sort_values(["task", "eligible", "found"], ascending=[True, False, False]).to_string(index=False))
    R = r.set_index(["task", "method"])
    k0 = ("classification", "gemsspm_K12_tau1")
    passing = []
    for lam in (1, 3, 10, 30):
        ok = {}
        k = ("regression", f"gemsspm_K12_tau1_learn_dup{lam:g}")
        if k in R.index:
            x = R.loc[k]
            ok["1"] = bool(x.complete and x.union <= 6.5 and x.found >= 3.8)
            print(f"\nlambda {lam}: 1 regression union {x.union:.2f} (<= 6.5), found {x.found:.2f} (>= 3.8) -> "
                  f"{'pass' if ok['1'] else 'FAIL'}")
        k = ("classification", f"gemsspm_K12_tau1_dup{lam:g}")
        if k in R.index and k0 in R.index:
            x, x0 = R.loc[k], R.loc[k0]
            dom = (x0.found >= x.found) and (x0.union <= x.union) and ((x0.found > x.found) or (x0.union < x.union))
            ok["2"] = bool(x.eligible and not dom)
            print(f"lambda {lam}: 2 classification eligible {x.eligible} (R1 {x.R1}, R2 {x.R2}, R3 {x.R3}, sparse "
                  f"{x['sparse']}); ({x.found:.2f}, {x.union:.1f}) vs unchanged ({x0.found:.2f}, {x0.union:.1f}) "
                  f"dominated {dom} -> {'pass' if ok['2'] else 'FAIL'}")
        if len(ok) == 2 and all(ok.values()):
            passing.append(lam)
    print("\nSUMMARY", f"PASS (smallest passing lambda {min(passing)}; passing {passing}; four values tried)"
          if passing else "FAIL (no lambda passes both rules; four values tried)")
    for task, g in r[r.frontier].groupby("task"):
        print(f"  frontier {task}: " + "; ".join(f"{q.method} ({q.found:.2f}, {q.union:.1f})"
                                               for _, q in g.sort_values("union").iterrows()))
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.dir, "PM_*_dup*.csv"))) if os.path.getsize(f) > 0],
                  ignore_index=True)
    print("\ndiagnostics per lambda, dataset and labels (means):")
    print(d.groupby(["pm_dup", "labels", "dataset"]).agg(
        fits=("seed", "size"), union=("union_direct", "mean"), found=("planted_found_union", "mean"),
        live=("n_comp_w01", "mean"), copies=("copies_w01", "mean"), distinct=("distinct_w01", "mean"),
        collision=("collision", "mean"), secs=("fit_seconds", "median")).round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "analyze", "count", "count-analyze", "supports-analyze", "slab-analyze",
                                     "ssl-analyze", "sweep-analyze", "shootout-analyze", "pm-analyze", "pmnoise-analyze",
                                     "recycle-analyze", "dup-analyze"])
    ap.add_argument("--dataset", choices=["diabetes", "preterm"])
    ap.add_argument("--method", choices=["GEMSS_default", "F3J_03"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--out")
    ap.add_argument("--dir")
    ap.add_argument("--ref-dir", dest="ref_dir", help="sec. 50.68: the sec. 50.53 shootout files")
    ap.add_argument("--dir2", help="sec. 50.70: the sec. 50.69 GEMSS-pm files (context)")
    ap.add_argument("--dir3", help="sec. 50.72: the sec. 50.71 GEMSS-pm noise files (context)")
    ap.add_argument("--prior", choices=["mc", "exact", "ss", "ssl", "mom", "adopted"], default="mc",
                    help="sec. 50.43; ssl: sec. 50.48; mom, adopted (regression default): sec. 50.53")
    ap.add_argument("--mom-tau", dest="mom_tau", type=float, default=1.0, help="sec. 50.53: MOM slab scale")
    ap.add_argument("--init-sd", dest="init_sd", type=float, default=None,
                    help="sec. 50.53: start the component means at N(0, init_sd^2) instead of GEMSS's N(0, 1)")
    ap.add_argument("--ssl-lam0", dest="ssl_lam0", type=float, default=47.1, help="sec. 50.48: SSL spike rate")
    ap.add_argument("--ssl-lam1", dest="ssl_lam1", type=float, default=1.0, help="sec. 50.48: SSL slab rate")
    ap.add_argument("--ssl-eps-rel", dest="ssl_eps_rel", type=float, default=1.0, help="sec. 50.48: smoothing x 1/lam0 (1.0: 0.1 froze the 1/L steps, see the plan)")
    ap.add_argument("--var-spike", dest="var_spike", type=float, default=0.03, help="sec. 50.43")
    ap.add_argument("--labels", choices=["real", "semi", "semireg"], default="real", help="sec. 50.43; semireg: 50.53")
    ap.add_argument("--supports-coeff", dest="supports_coeff", type=float, default=None,
                    help="sec. 50.45: sss estimator with 100 x coeff random supports (gemss sample_more_priors_coeff)")
    ap.add_argument("--n-iter", dest="n_iter", type=int, default=None, help="override 6000 (timing only)")
    ap.add_argument("--var-slab", dest="var_slab", type=float, default=None, help="sec. 50.47: slab s.d. (default 32)")
    a = ap.parse_args()
    {"fit": fit_mode, "analyze": analyze_mode, "count": count_mode, "count-analyze": count_analyze,
     "supports-analyze": supports_analyze, "slab-analyze": slab_analyze, "ssl-analyze": ssl_analyze,
     "sweep-analyze": sweep_analyze, "shootout-analyze": shootout_analyze, "pm-analyze": pm_analyze,
     "pmnoise-analyze": pmnoise_analyze, "recycle-analyze": recycle_analyze,
     "dup-analyze": dup_analyze}[a.mode](a)


if __name__ == "__main__":
    main()
