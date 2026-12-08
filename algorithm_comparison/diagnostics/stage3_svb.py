"""Plan sec. 50.58, option C stage 3: our single-component logistic spike-and-slab VB (the replicated implementation,
experiments/replication/ray2020_spike-slab-vb-logistic/svb_logistic.py) on the battery data of sec. 50.43.
Settings: sequential CAVI, Laplace slab lambda 1, mean-field q(w) with a0 = b0 = 1, entropy stopping (1e-5, cap 1000),
eta from the start; start mu = 0, sigma = 1, gamma = 1/2 (no R).
Data: core_padding's X (standardised on all samples) for diabetes / preterm; labels 'real' (one fit) or 'semi'
(replicates; 5 planted effects, core_padding.semi_labels).
Rows: the battery columns (count = |gamma > 0.5|, union = the selection, max |mu| among the selected, planted found with
near-duplicates |r| >= 0.9), n_iter, hit_cap, elbo.
Usage: stage3_svb.py --dataset diabetes --labels real|semi --seeds ... --out x.csv
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for q in (ROOT, HERE, os.path.join(ROOT, "scripts"),
          os.path.join(os.path.dirname(ROOT), "experiments", "replication", "ray2020_spike-slab-vb-logistic")):
    sys.path.insert(0, q)
import core_padding as cp                                   # noqa: E402
import svb_logistic as svb                                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["diabetes", "preterm"])
    ap.add_argument("--labels", required=True, choices=["real", "semi"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from d_select import real_data
    from sklearn.preprocessing import StandardScaler
    df, y_real, _ = real_data(a.dataset)
    X = np.nan_to_num(StandardScaler().fit_transform(df.values.astype(float)))
    n, p = X.shape
    R = np.nan_to_num(np.corrcoef(X, rowvar=False))
    rows = []
    for seed in (a.seeds if a.labels == "semi" else a.seeds[:1]):
        if a.labels == "semi":
            y, eff, b = cp.semi_labels(X, a.dataset, seed)
        else:
            y, eff = y_real, np.array([], int)
        t0 = time.perf_counter()
        f = svb.fit(X, y, np.zeros(p), np.ones(p), np.full(p, 0.5), np.arange(p), mode="seq", w_mode="vb",
                    stop="entropy", eta_init="start")
        secs = time.perf_counter() - t0
        sel = np.flatnonzero(f["gamma"] > 0.5)
        found = int(sum(any(abs(R[e, j]) >= 0.9 for j in sel) for e in eff)) if len(eff) else np.nan
        rows.append(dict(dataset=a.dataset, labels=a.labels, prior="svb_qw", seed=seed, n=n, p=p,
                         median_count=float(len(sel)), mean_count=float(len(sel)), share2plus=float(len(sel) >= 2),
                         padding_share=0.0, max_abs_mu=float(np.abs(f["mu"][sel]).max()) if len(sel) else 0.0,
                         top_abs_mu=float(np.abs(f["mu"][sel]).max()) if len(sel) else 0.0, union_direct=len(sel),
                         planted_found_union=found, n_iter=f["n_iter"], hit_cap=f["hit_cap"], elbo=f["elbo"],
                         fit_seconds=secs, selected=",".join(map(str, sel)), planted=";".join(map(str, eff)),
                         counts=str(len(sel))))
        print(f"  {a.dataset} {a.labels} seed {seed}: selected {len(sel)} {list(sel)[:8]} max|mu| "
              f"{rows[-1]['max_abs_mu']:.2f}" + (f" planted found {found}" if len(eff) else "") +
              f" n_iter {f['n_iter']} ({secs:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
