"""Scores the replication runs against CLAIM.md (rules fixed there, applied once).
Usage: score.py <dir with REP_*.csv>
Mean rule: |ours - paper| <= 2 sqrt(s_paper^2 / 200 + s_ours^2 / R_ours) + 0.005. Bound rule (printed 1.00 +- 0.00): pass if
>= 0.99, undecidable in [0.97, 0.99), fail below. Length bands (printed 0.00 +- 0.00): pass <= 0.005, undecidable <= 0.01.
Ordering C6: Lap < Gauss on FDR, l2, MSPE with the paired 95 % CI excluding 0. Outcome (CLAIM.md "Not reproduced if"):
NOT REPRODUCED if C2, C3 and C4 all fail or C6 fails; REPRODUCED if every scored claim passes; otherwise PARTLY. CA1: >= 90 % of data sets with max |dgamma|
<= 0.05, identical selections, and max relative mu difference on the jointly selected <= 5 %.
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats

PAPER = {  # (test, metric): (value, sd, rule)
    (0, "tpr"): (1.00, 0.00, "bound"), (0, "fdr"): (0.03, 0.10, "mean"), (0, "l2"): (0.57, 0.37, "mean"),
    (0, "mspe"): (0.04, 0.02, "mean"),
    (0, "cov_nz"): (1.00, 0.00, "bound"), (0, "len_nz"): (2.87, 0.14, "mean"), (0, "cov_z"): (1.00, 0.00, "bound"),
    (0, "len_z"): (0.00, 0.00, "length"),
    (1, "cov_nz"): (0.82, 0.19, "mean"), (1, "len_nz"): (2.56, 0.20, "mean"), (1, "cov_z"): (1.00, 0.00, "bound"),
    (1, "len_z"): (0.01, 0.01, "mean"),
    (2, "cov_nz"): (0.94, 0.11, "mean"), (2, "len_nz"): (2.27, 0.16, "mean"), (2, "cov_z"): (1.00, 0.00, "bound"),
    (2, "len_z"): (0.00, 0.00, "length"),
    (3, "cov_nz"): (0.38, 0.12, "mean"), (3, "len_nz"): (1.33, 0.32, "mean"), (3, "cov_z"): (0.99, 0.01, "mean"),
    (3, "len_z"): (0.03, 0.01, "mean"),
}
GAUSS = {"tpr": (1.00, 0.00, "bound"), "fdr": (0.84, 0.04, "mean"), "l2": (3.34, 0.46, "mean"), "mspe": (0.25, 0.03, "mean")}
CLAIM_OF = {"tpr": "C1", "fdr": "C2", "l2": "C3", "mspe": "C4"}


def judge(x, val, sd, rule):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    m, s, R = x.mean(), x.std(ddof=1), len(x)
    if rule == "bound":
        return m, s, "pass" if m >= 0.99 else ("undecidable" if m >= 0.97 else "FAIL"), "≥ 0.99"
    if rule == "length":
        return m, s, "pass" if m <= 0.005 else ("undecidable" if m <= 0.01 else "FAIL"), "≤ 0.005"
    tol = 2 * np.sqrt(sd ** 2 / 200 + s ** 2 / R) + 0.005
    return m, s, "pass" if abs(m - val) <= tol else "FAIL", f"± {tol:.3f}"


def main():
    pat = sys.argv[2] if len(sys.argv) > 2 else "REP_*.csv"          # second run: REP2_*.csv
    d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(sys.argv[1], pat)) if os.path.getsize(f) > 0],
                  ignore_index=True)
    d = d.drop_duplicates(["test", "rep", "arm"])
    print("runs per (test, arm):", d.groupby(["test", "arm"]).size().unstack().to_string())
    if "hit_cap" in d:
        print("share of fits hitting the iteration cap:", d.groupby(["test", "arm"]).hit_cap.mean().unstack().round(2).to_string())
    for arm in ["ours_jac", "ours_jac_new", "ours_seq", "pkg_lap", "ours_jac_ent", "ours_jac_der", "ours_seq_der",
                "ours_seq_qw", "ours_jac_qw"]:
        g = d[d.arm == arm]
        if g.empty:
            continue
        print(f"\n== {arm}" + ("  (AS PUBLISHED: the verdict)" if arm == "ours_jac" else ""))
        out = []
        for (t, met), (val, sd, rule) in PAPER.items():
            x = g[g.test == t][met]
            if x.empty:
                continue
            m, s, res, tol = judge(x, val, sd, rule)
            c = CLAIM_OF.get(met, {0: "C7", 1: "C8", 2: "C9", 3: "C10"}[t]) if t == 0 else {1: "C8", 2: "C9", 3: "C10"}[t]
            out.append(dict(claim=c, test=t, metric=met, paper=f"{val:.2f} ± {sd:.2f}", ours=f"{m:.3f} ± {s:.3f}",
                            n=len(x), tolerance=tol, result=res))
        print(pd.DataFrame(out).to_string(index=False))
        fails = {(r["claim"], r["metric"]) for r in out if r["result"] == "FAIL"}
        partners = (["pkg_gauss"] if arm == "pkg_lap" else ["ours_gauss_qw", "ours_gauss"] if arm.endswith("_qw")
                    else ["ours_gauss"])
        for gname in partners:
            gg = d[(d.arm == gname) & (d.test == 0)]
            if gg.empty:
                continue
            print(f"   -- Gauss partner: {gname}")
            for met, (val, sd, rule) in GAUSS.items():
                if not gg.empty:
                    m, s, res, tol = judge(gg[met], val, sd, rule)
                    print(f"   C5 Gauss slab ({gname}) {met}: paper {val:.2f} ± {sd:.2f},"
                          f" ours {m:.3f} ± {s:.3f} ({tol}) -> {res}")
            lap = g[g.test == 0].set_index("rep"); gau = gg.set_index("rep")
            ok6 = True
            for met in ("fdr", "l2", "mspe"):
                common = lap.index.intersection(gau.index)
                if len(common) < 2:
                    ok6 = False; continue
                x = (lap.loc[common, met] - gau.loc[common, met]).values
                m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
                good = m + h < 0
                ok6 &= good
                print(f"   C6 ordering {met}: Lap - Gauss {m:+.3f} [{m - h:+.3f}, {m + h:+.3f}] -> {'pass' if good else 'FAIL'}")
            core_fail = all(("C2", "fdr") in fails and ("C3", "l2") in fails and ("C4", "mspe") in fails for _ in [0])
            nr = core_fail or not ok6
            n_pass = sum(r["result"] == "pass" for r in out) + (1 if ok6 else 0)
            n_all = len(out) + 1
            outcome = ("NOT REPRODUCED" if nr else "REPRODUCED" if n_pass == n_all else "PARTLY REPRODUCED")
            print(f"   -> {arm}: {n_pass} of {n_all} claims pass (C1-C4, C7-C10 cells and C6); 'not reproduced if' met: "
                  f"{nr} -> outcome {outcome}")
    m = d[d.arm == "ours_mimic"].dropna(subset=["ca_max_dgamma"])
    if len(m):
        a = (m.ca_max_dgamma <= 0.05).mean(); b = m.ca_same_sel.astype(bool).mean(); c = (m.ca_max_rel_mu <= 0.05).mean()
        print(f"\n== CA1 code agreement ({len(m)} data sets): max|dgamma| <= 0.05 in {a:.0%}, identical selections in {b:.0%},"
              f" mu within 5 % in {c:.0%} -> {'pass' if min(a, b, c) >= 0.9 else 'FAIL'}")
        print(m[["rep", "ca_max_dgamma", "ca_same_sel", "ca_max_rel_mu"]].describe().round(4).to_string())


if __name__ == "__main__":
    main()
