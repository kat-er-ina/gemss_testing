"""Plan sec. 50.66 E3: refits with the compiled engine against the Python-path results.
Usage: analyze_engine_e3.py <old stage4 dir> <new stage4_nb dir>
Per dataset: |KL_new - KL_old| <= 3 sqrt(se_old^2 + se_new^2) (Monte Carlo noise of the two KL estimates; the
references are identical). Then the sec. 50.63 rules on the new regression results (sec. 50.65 rules: run
analyze_stage4_logit.py on the new directory).
"""
import glob, os, sys
import numpy as np, pandas as pd


def load(d, pat):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, pat)))], ignore_index=True)


def main():
    old, new = sys.argv[1], sys.argv[2]
    rows = []
    a, b = load(old, "LI2_*.csv").set_index("id"), load(new, "LI2_*.csv").set_index("id")
    for col in ("our_mix", "our_mf"):
        dd = (b[f"{col}_kl"] - a.loc[b.index, f"{col}_kl"]).abs()
        tol = 3 * np.sqrt(a.loc[b.index, f"{col}_kl_se"] ** 2 + b[f"{col}_kl_se"] ** 2) + 1e-9
        rows.append(("regression " + col, len(dd), float((dd <= tol).mean()), float(dd.max()), float(dd.median())))
    key = ["id", "strength"]
    a, b = load(old, "LG_*.csv").set_index(key), load(new, "LG_*.csv").set_index(key)
    for col in ("A_pm", "A_mf", "B_pm", "B_mf"):
        dd = (b[f"{col}_kl"] - a.loc[b.index, f"{col}_kl"]).abs()
        tol = 3 * np.sqrt(a.loc[b.index, f"{col}_kl_se"] ** 2 + b[f"{col}_kl_se"] ** 2) + 1e-9
        rows.append(("classification " + col, len(dd), float((dd <= tol).mean()), float(dd.max()), float(dd.median())))
    t = pd.DataFrame(rows, columns=["fit", "datasets", "share within 3 s.e.", "max |diff|", "median |diff|"])
    print(t.to_string(index=False))
    allshare = float(np.average(t["share within 3 s.e."], weights=t.datasets))
    print(f"E3 KL agreement: {allshare:.1%} of fits within 3 s.e. -> {'pass' if allshare >= 0.99 else 'FAIL'}")
    # sec. 50.63 rules on the new regression results
    d = load(new, "LI2_*.csv")
    beat = float((d.our_mix_kl < d.mf_kl).mean())
    g = d.groupby(["groups", "rho"]).agg(new=("our_mix_kl", "mean"), li=("li_kl", "mean"))
    cells = bool((g.new <= 1.25 * g.li + 0.01).all())
    g2 = float(g.loc[("g2", 0.9), "new"])
    print(f"sec. 50.63 rules on new: beat MF {beat:.1%} (>= 99 %: {'pass' if beat >= 0.99 else 'FAIL'}); "
          f"two-group rho 0.9 {g2:.3f} vs Li 0.676 ({'pass' if g2 <= 0.676 else 'FAIL'}); all cells within 1.25 x Li + 0.01: "
          f"{'pass' if cells else 'FAIL'}")
    first = load(old, "LI_*.csv").groupby(["groups", "rho"]).our_mix_kl.mean()
    worse = float((g.new - first).max())
    print(f"   no cell worse than sec. 50.61 by > 0.01: largest change {worse:+.4f} -> {'pass' if worse <= 0.01 else 'FAIL'}")
    print(g.round(4).to_string())


if __name__ == "__main__":
    main()
