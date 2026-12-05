"""Plan sec. 44: tab:RQ2 under the published protocol (selection on all data) and with selection inside the CV.
Usage: analyze_rq2_honest.py <results dir> [<more dirs>]
Means over repetitions (rep 0 = the paper's folds, also shown alone). Weighted F1, as the paper's scorer.
Sec. 50.39: further directories add F3J_03 (the adopted classification default) and repetitions 3-9 of GEMSS_default.
The tables use repetitions 0-2 only (the sec. 44 set, so every method has the same splits); a final section compares
F3J_03 with GEMSS_default paired over all common repetitions. Reading fixed in the brief (user 2026-12-05: "go"), on
honest F1 (selection and end-model choice inside the CV, mean over ranks), per dataset: AS GOOD if the 95 % CI of the
paired difference has its lower end above -0.02; WORSE if its upper end is below 0; otherwise INCONCLUSIVE. Diabetes and
preterm carry the reading; PCOS diagnosis is the weak-signal control (descriptive).
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
ORDER = ["GEMSS_default", "GEMSS_outlier", "F3J_03", "RandLasso_ensemble", "EnumLasso", "Masking_logistic", "ALFESE_mi",
         "BBSSL"]

dall = pd.concat([pd.read_csv(f) for dr in sys.argv[1:] for f in glob.glob(os.path.join(dr, "*.csv"))
                  if os.path.getsize(f) > 0], ignore_index=True)
d = dall[dall.rep <= 2]                                 # the sec. 44 repetitions: the same splits for every method
pub, ins = d[d.protocol == "published"], d[d.protocol == "inside"]
fmt = lambda a, lo, hi: f"{a:.2f} [{lo:.2f}-{hi:.2f}]" if pd.notna(a) else "n/a"
for ds in ["diabetes", "preterm", "pcos"]:
    rows = []
    for m in ORDER:
        P, I = pub[(pub.dataset == ds) & (pub.method == m)], ins[(ins.dataset == ds) & (ins.method == m)]
        if P.empty and I.empty:
            continue
        r = dict(method=m, reps=f"{len(P)}/{len(I)}")
        if len(P):
            r.update(pub_nsol=P.nsol.mean(), pub_F1=fmt(P.f1_avg.mean(), P.f1_min.mean(), P.f1_max.mean()),
                     pub_dissim=P.dissim.mean())
        if len(I):
            r.update(in_nsol=I.nsol.mean(), honest_F1=fmt(I.f1_avg.mean(), I.f1_min.mean(), I.f1_max.mean()),
                     in_best11=I.f1_b11_avg.mean(), in_dissim=I.dissim.mean())
        if len(P) and len(I):
            r["drop_avg"] = I.f1_avg.mean() - P.f1_avg.mean()
        rows.append(r)
    print(f"\n================ {ds}  (pub = selection on all data; honest = selection and end-model choice inside the CV;"
          f" in_best11 = selection inside, best of 11 on held-out)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    r0 = d[(d.dataset == ds) & (d.rep == 0)]
    if len(r0):
        print("rep 0 only (the paper's folds):")
        print(r0.pivot_table(index="method", columns="protocol", values="f1_avg").reindex(
            [m for m in ORDER if m in set(r0.method)]).round(3).to_string())


def _ci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


if "F3J_03" in set(dall.method):
    print("\n================ sec. 50.39: F3J_03 - GEMSS_default, paired by repetition (all common repetitions)")
    for ds in ["diabetes", "preterm", "pcos"]:
        for proto, col in (("inside", "f1_avg"), ("inside", "f1_min"), ("inside", "f1_max"), ("published", "f1_avg")):
            g = dall[(dall.dataset == ds) & (dall.protocol == proto)]
            a = g[g.method == "F3J_03"].set_index("rep")[col]; b = g[g.method == "GEMSS_default"].set_index("rep")[col]
            common = sorted(set(a.index) & set(b.index))
            if len(common) < 2:
                print(f"  {ds} {proto} {col}: {len(common)} common repetitions"); continue
            m, lo, hi = _ci(a[common].values - b[common].values)
            tag = ""
            if proto == "inside" and col == "f1_avg":
                tag = "AS GOOD" if lo > -0.02 else ("WORSE" if hi < 0 else "INCONCLUSIVE")
                tag = f"-> {tag}" + ("  (control, descriptive)" if ds == "pcos" else "")
            print(f"  {ds:8s} {'honest' if proto == 'inside' else 'published':9s} {col:6s} reps {len(common):2d}: "
                  f"F3J_03 {a[common].mean():.3f}  GEMSS {b[common].mean():.3f}  diff {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {tag}")
        g = dall[(dall.dataset == ds) & (dall.protocol == "inside")]
        print(f"  {ds:8s} solutions per fold: F3J_03 {g[g.method == 'F3J_03'].nsol.mean():.1f}, "
              f"GEMSS {g[g.method == 'GEMSS_default'].nsol.mean():.1f}")
