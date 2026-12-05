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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "analyze"])
    ap.add_argument("--dataset", choices=["diabetes", "preterm"])
    ap.add_argument("--method", choices=["GEMSS_default", "F3J_03"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--out")
    ap.add_argument("--dir")
    a = ap.parse_args()
    fit_mode(a) if a.mode == "fit" else analyze_mode(a)


if __name__ == "__main__":
    main()
