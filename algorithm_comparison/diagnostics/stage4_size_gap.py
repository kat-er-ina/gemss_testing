"""Sec. 50.65 diagnostic: where does GEMSS-pm's shortfall in expected size against the logistic reference sit?
PIP gaps (GEMSS-pm minus reference, part B) split into the grouped predictors, the signals outside the groups and
the null predictors, on the first `--n` datasets of a cell. Same data, fits and references as stage4_logit_check.py.
Usage: stage4_size_gap.py --cell g2_0.99 --strength 2.5 --n 10"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stage4_logit_check as lc, stage4_refs as rf
ap = argparse.ArgumentParser(); ap.add_argument("--cell"); ap.add_argument("--strength", type=float); ap.add_argument("--n", type=int)
ap.add_argument("--amvi", default=os.path.expanduser("~/Github/Kat-er-ina/adaptive-mixture-spike-slab")); a = ap.parse_args()
sys.path.insert(0, os.path.join(a.amvi, "src"))
from amvi.data import make_one_triplet, make_two_triplets
g, rho = a.cell.split("_"); rho = float(rho)
cfgs = [c for c in json.load(open(os.path.join(a.amvi, "results", "datasets.json")))
        if c["p"] == 10 and c["rho"] == rho and ("groups" in c) == (g == "g2")][:a.n]
acc = {"grouped": [], "signal outside": [], "null": []}
for c in cfgs:
    if g == "g1":
        X, _, beta, _, block = make_one_triplet(c); B = sorted(int(b) for b in block)
    else:
        d = make_two_triplets(c); X, beta = d["x"], d["truth"]; B = sorted(int(b) for b in d["groups"].ravel())
    beta = beta * (a.strength / c["signal"])
    rl = np.random.default_rng([c["data_seed"], 50064, int(round(10 * a.strength))])
    y = (rl.random(len(X)) < 1 / (1 + np.exp(-X @ beta))).astype(float)
    ref = rf.is_logistic(X, y, 1.0, lc.PRIOR, M=2000, seed=c["numerical_seed"])
    mix = lc.fit(X, y, 10, c["numerical_seed"])
    gap = mix.pip() - ref["pip"]
    grp = np.zeros(10, bool); grp[B] = True
    acc["grouped"].append(gap[grp].sum()); acc["signal outside"].append(gap[~grp & (beta != 0)].sum())
    acc["null"].append(gap[~grp & (beta == 0)].sum())
    print(c["id"], "ref PIP grouped", np.round(ref["pip"][grp], 2), "pm", np.round(mix.pip()[grp], 2), flush=True)
for k, v in acc.items():
    print(f"{k:15s} summed PIP gap: mean {np.mean(v):+.2f} (range {np.min(v):+.2f} .. {np.max(v):+.2f})")
