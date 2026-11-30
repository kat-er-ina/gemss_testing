"""Plan sec. 50.14-50.15 reference check: each stage-1c F3J prior (C_<design>_*.csv) paired over seeds against each
method of the regime map (G_*/H_*.csv) at its best grid setting by seed-mean planted recovery.
Usage: pair_retuned.py <prior results dir>.   Prints F3J - method, mean [95 % t-CI] wins/25, recovery | union-F1."""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats
L = sys.argv[1]
designs = {"distinct": "G_", "equicorr": "H_equicorr_", "latr5": "H_latr5_", "latr10": "H_latr10_",
           "latr2p1000": "H_latr2p1000_"}
cfile = {"distinct": "C_distinct_", "equicorr": "C_equicorr_", "latr5": "C_latr5_", "latr10": "C_latr10_",
         "latr2p1000": "C_latr2p1000_"}
def ci(d):
    d = np.asarray(d, float); m = d.mean(); h = stats.t.ppf(.975, len(d)-1) * d.std(ddof=1) / np.sqrt(len(d))
    return f"{m:+.3f} [{m-h:+.3f},{m+h:+.3f}]{'*' if abs(m)>h else ' '} {int((d>0).sum())}/{len(d)}"
for dn, pre in designs.items():
    fs = [f for f in glob.glob(os.path.join(L, pre + "*.csv")) if "BBSSL" not in f]
    if not fs: continue
    B = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).dropna(subset=["planted_recovery", "union_f1"])
    cf = sorted(glob.glob(os.path.join(L, cfile[dn] + "*.csv")))
    print(f"\n==== {dn}: baselines seeds {sorted(B.seed.unique())[:3]}..{len(B.seed.unique())}; C files {len(cf)}")
    best = {}
    for m, g in B.groupby("method"):
        hp = g.groupby("hp").planted_recovery.mean().idxmax()
        best[m] = g[g.hp == hp].set_index("seed")
    for f in cf:
        C = pd.read_csv(f).set_index("seed"); lab = os.path.basename(f)[len(cfile[dn]):-4]
        print(f"  F3J {lab:14s} rec {C.planted_recovery.mean():.3f} uF1 {C.union_f1.mean():.3f}   (F3J - method: recovery | union-F1)")
        for m, g in best.items():
            s = C.index.intersection(g.index)
            print(f"     {m:10s} n={len(s):2d}  {ci(C.loc[s,'planted_recovery']-g.loc[s,'planted_recovery'])}  |  "
                  f"{ci(C.loc[s,'union_f1']-g.loc[s,'union_f1'])}")
