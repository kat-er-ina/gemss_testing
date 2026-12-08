"""Scores plan sec. 50.64 (rules fixed there). Usage: analyze_stage4_logit.py <dir with LG_*.csv>"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats


def ci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def main():
    d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(sys.argv[1], "LG_*.csv"))], ignore_index=True)
    print("datasets", len(d), "per cell:", d.groupby(["strength", "groups", "rho"]).size().unique())
    print(f"IS reference: max log Z s.e. {d.B_logZ_se.max():.4f}; smallest ESS (of 2,000) among supports with mass > 1e-3:"
          f" min {d.B_min_ess.min():.0f}, 5th percentile {d.B_min_ess.quantile(0.05):.0f}")
    ok = {}
    # part A
    negA = sum(int((d[f"A_{t}_kl"] < -3 * d[f"A_{t}_kl_se"]).sum()) for t in ("pm", "mf"))
    shareA = float((d.A_pm_kl < d.A_mf_kl).mean())
    ok["A_kl_nonneg"] = negA == 0; ok["A_beat_mf"] = shareA >= 0.99
    print(f"\nA: KL < -3 s.e. in {negA} fits (min KL pm {d.A_pm_kl.min():.4f}, mf {d.A_mf_kl.min():.4f}) -> "
          f"{'pass' if negA == 0 else 'FAIL'}")
    print(f"A: GEMSS-pm KL below mean field on {shareA:.1%} -> {'pass' if ok['A_beat_mf'] else 'FAIL'}")
    # part B
    seB = lambda t: np.sqrt(d[f"B_{t}_kl_se"] ** 2 + d.B_logZ_se ** 2)
    negB = sum(int((d[f"B_{t}_kl"] < -3 * seB(t)).sum()) for t in ("pm", "mf"))
    ok["B_kl_nonneg"] = negB == 0
    print(f"B: KL < -3 s.e. in {negB} fits (min KL pm {d.B_pm_kl.min():.4f}, mf {d.B_mf_kl.min():.4f}) -> "
          f"{'pass' if negB == 0 else 'FAIL'}")
    rows = []
    for (s, g, r), x in d.groupby(["strength", "groups", "rho"]):
        tv = ci(x.B_pm_tv - x.B_mf_tv); pp = ci(x.B_pm_pip - x.B_mf_pip)
        sz = float(np.mean(np.abs(x.B_pm_size - x.B_ref_size)))
        rows.append(dict(strength=s, design=g, rho=r, A_kl_pm=x.A_pm_kl.mean(), A_kl_mf=x.A_mf_kl.mean(),
                         B_kl_pm=x.B_pm_kl.mean(), B_kl_mf=x.B_mf_kl.mean(), B_beat=(x.B_pm_kl < x.B_mf_kl).mean(),
                         tv_pm=x.B_pm_tv.mean(), tv_mf=x.B_mf_tv.mean(), tv_diff_hi=tv[2],
                         pip_pm=x.B_pm_pip.mean(), pip_mf=x.B_mf_pip.mean(), pip_diff_hi=pp[2],
                         size_pm=x.B_pm_size.mean(), size_mf=x.B_mf_size.mean(), size_ref=x.B_ref_size.mean(),
                         size_absdiff=sz, nsol=x.B_pm_nsol.mean(), ybar=x.ybar.mean()))
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
    ok["B_tv"] = bool((t.tv_diff_hi < 0).all()); ok["B_pip"] = bool((t.pip_diff_hi < 0).all())
    ok["B_size_strong"] = bool((t[t.strength == 2.5].size_absdiff <= 1).all())
    print(f"B: support TV below mean field in every cell (upper 95 % limit < 0): {'pass' if ok['B_tv'] else 'FAIL'}")
    print(f"B: PIP error below mean field in every cell: {'pass' if ok['B_pip'] else 'FAIL'}")
    print(f"B: strength 2.5, mean |size - reference size| <= 1 in every cell: {'pass' if ok['B_size_strong'] else 'FAIL'}"
          f" (values {t[t.strength == 2.5].size_absdiff.round(2).tolist()})")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})
    # diagnostics (not pass rules): signed size gaps in both parts, separating the bound from the family
    g = d.groupby(["strength", "groups", "rho"])
    diag = pd.DataFrame({"A_ref": g.A_ref_size.mean(), "A_pm-ref": g.apply(lambda x: (x.A_pm_size - x.A_ref_size).mean(),
                                                                         include_groups=False),
                         "A_mf-ref": g.apply(lambda x: (x.A_mf_size - x.A_ref_size).mean(), include_groups=False),
                         "B_ref": g.B_ref_size.mean(), "B_pm-ref": g.apply(lambda x: (x.B_pm_size - x.B_ref_size).mean(),
                                                                         include_groups=False),
                         "B_mf-ref": g.apply(lambda x: (x.B_mf_size - x.B_ref_size).mean(), include_groups=False),
                         "B_pm_over": g.apply(lambda x: (x.B_pm_size > x.B_ref_size).mean(), include_groups=False)})
    print("\nsigned size gaps (expected number selected minus the reference's):")
    print(diag.round(2).to_string())


if __name__ == "__main__":
    main()
