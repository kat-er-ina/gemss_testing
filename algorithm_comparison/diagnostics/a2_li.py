"""Plan sec. 50.105: A2 on Li et al.'s 250 problems at p = 10, against a certificate per problem.

Data     Li et al.'s results/datasets.json regenerated with their generator (amvi.data, their clone b8341d8, run, not
         vendored), as stage4_li_check.py: one group (rho 0.7, 0.9), two groups (rho 0.7, 0.9, 0.99), 50 each; n 80;
         their model sigma = tau = 1, omega = 5/p (= our given-one-fixed).
A2       the method as it stands: a2_listed.run_listed, arm lbuild (listed build-up, 5 starts, start chosen by the listed
         KL), K = 10 and K = 1. At p 10 every set can be listed.
GEMSS-pm refit as sec. 50.63 (stage4_li_check.py --start ms: K 10, screened starts, component 1 from the best of 10
         mean-field fits, 300 iterations, S 256); its fitted mixture (alpha, weights) is kept and scored exactly.
Scores   KL over sets = KL(q(set) || p(set | y)), exact over all 1,024 sets (a2_exact.kl_gamma); grouped-support TV
         over Li et al.'s grouped predictors (3, or all 6 jointly, as their tv / group_union_tv); PIP error = mean over
         the 10 features of |PIP_q - PIP_exact|.
Theirs   one group: records.json Mixture / MFVI kl, tv, pip (total KL only); two groups: records.csv original / baseline
         posterior_kl, support_kl, conditional_kl_estimate, group_union_tv, pip_mae.
Cert     certificate per problem = min(GEMSS-pm's KL over sets, Li et al.'s support_kl where saved).
Usage    a2_li.py --check
         a2_li.py --cells g1_0.7 g2_0.99 [--reps 0 1 ...] --out x.csv [--amvi <their clone>]
"""
import argparse, csv, json, os, sys, time
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "wrappers")); sys.path.insert(0, HERE)
import explicit_mix as em                                  # noqa: E402
import a2_exact as ax                                      # noqa: E402
import a2_listed as al                                     # noqa: E402

AMVI = os.path.expanduser("~/Github/Kat-er-ina/adaptive-mixture-spike-slab")
CELLS = ("g1_0.7", "g1_0.9", "g2_0.7", "g2_0.9", "g2_0.99")


def problems(amvi, cells, reps):
    """Yields (cell, cfg, X, y, B, theirs) in the order of their datasets.json, as stage4_li_check.py."""
    sys.path.insert(0, os.path.join(amvi, "src"))
    from amvi.data import make_one_triplet, make_two_triplets
    cfgs = json.load(open(os.path.join(amvi, "results", "datasets.json")))
    rec1 = {r["id"]: r for r in json.load(open(os.path.join(amvi, "results", "one_triplet", "records.json")))}
    rec2 = {}
    for r in csv.DictReader(open(os.path.join(amvi, "results", "two_triplets", "records.csv"))):
        rec2[(r["dataset"], r["method"])] = r
    for cell in cells:
        g, rho = cell.split("_"); rho = float(rho)
        for c in cfgs:
            if c["p"] != 10 or c["rho"] != rho or ("groups" in c) != (g == "g2") or c["replicate"] not in reps:
                continue
            assert (c["sigma"], c["tau"], c["omega"]) == (1.0, 1.0, 0.5), c["id"]
            if g == "g1":
                X, y, _, _, block = make_one_triplet(c); B = sorted(int(b) for b in block)
                r = rec1[c["id"]]["methods"]
                theirs = dict(li_kl=r["Mixture"]["kl"], mf_kl=r["MFVI"]["kl"], li_tv=r["Mixture"]["tv"],
                              mf_tv=r["MFVI"]["tv"], li_pip=r["Mixture"]["pip"], mf_pip=r["MFVI"]["pip"],
                              li_support_kl=np.nan, mf_support_kl=np.nan, li_cond_kl=np.nan, li_K=int(rec1[c["id"]]["components"]))
            else:
                d = make_two_triplets(c); X, y = d["x"], d["y"]; B = sorted(int(b) for b in d["groups"].ravel())
                rb, ro = rec2[(c["id"], "baseline")], rec2[(c["id"], "original")]
                theirs = dict(li_kl=float(ro["posterior_kl"]), mf_kl=float(rb["posterior_kl"]),
                              li_tv=float(ro["group_union_tv"]), mf_tv=float(rb["group_union_tv"]),
                              li_pip=float(ro["pip_mae"]), mf_pip=float(rb["pip_mae"]),
                              li_support_kl=float(ro["support_kl"]), mf_support_kl=float(rb["support_kl"]),
                              li_cond_kl=float(ro["conditional_kl_estimate"]), li_K=int(ro["components"]))
            yield cell, c, np.asarray(X, float), np.asarray(y, float), B, theirs


def scores(alpha, lw, ex, B):
    M = ex["masks"].astype(float); lp = ex["logprob"]
    tv = 0.5 * np.abs(ax.group_probs(alpha, lw, B) - ax.exact_group(ex, B)).sum()
    pip = np.exp(lw) @ np.clip(alpha, 0, 1)
    return ax.kl_gamma(alpha, lw, M, lp), float(tv), float(np.mean(np.abs(pip - ex["pip"])))


def register(cell, c, X, y, B):
    name = "li_" + cell
    ax.EXTERNAL[(name, c["replicate"])] = (X, y, c["sigma"], [B], list(range(X.shape[1])), [])
    return name


def gemss_pm(X, y, c, ex, B, K=10):
    """Sec. 50.63 refit (stage4_li_check.py --start ms); returns scores of the fitted mixture and its joint KL estimate."""
    t0 = time.perf_counter()
    m = em.ExplicitMixture(X, y, K=K, sigma=c["sigma"], tau=c["tau"], omega=c["omega"], seed=c["numerical_seed"],
                           engine="auto")
    m.init_screened(sweeps=30)
    m.meanfield_multistart(0)
    m.fit(n_iter=300, S=256, coupled=True)
    secs = time.perf_counter() - t0
    L, se = m.objective(S=16384)
    kl, tv, pip = scores(m.alpha, m.lw - logsumexp(m.lw), ex, B)
    return dict(pm_kl_sets=kl, pm_kl_joint=L + ex["logZ"], pm_kl_joint_se=se, pm_tv=tv, pm_pip=pip, pm_secs=secs,
                pm_alpha=";".join(f"{v:.6g}" for v in m.alpha.ravel()), pm_lw=";".join(f"{v:.6g}" for v in m.lw))


def run(cell, c, X, y, B, theirs):
    ex = em.exact_posterior(X, y, c["sigma"], c["tau"], c["omega"])
    name = register(cell, c, X, y, B)
    row = dict(id=c["id"], cell=cell, rep=c["replicate"], **theirs)
    row.update(gemss_pm(X, y, c, ex, B))
    for K in (10, 1):
        r, rc = al.run_listed(name, c["replicate"], K, n_each=5, arms=("lbuild",), ex=ex)
        z = np.array(rc["lbuild"][r["lbuild_pick"]]["z"]); p = X.shape[1]
        kl, tv, pip = scores(1 / (1 + np.exp(-z[:K * p].reshape(K, p))), z[K * p:] - logsumexp(z[K * p:]), ex, B)
        assert abs(kl - r["lbuild_kl"]) < 1e-4 and abs(tv - r["lbuild_tv"]) < 1e-4, (kl, r["lbuild_kl"], tv, r["lbuild_tv"])
        row.update({f"a2k{K}_kl": r["lbuild_kl"], f"a2k{K}_kl_bestexact": r["lbuild_kl_bestexact"], f"a2k{K}_pip": pip,
                    f"a2k{K}_kl_starts": r["lbuild_kl_starts"], f"a2k{K}_tv": r["lbuild_tv"],
                    f"a2k{K}_live": r["lbuild_live"], f"a2k{K}_distinct": r["lbuild_distinct"],
                    f"a2k{K}_comps": r["lbuild_comps"], f"a2k{K}_sec": r["lbuild_sec"],
                    f"a2k{K}_n_scored": r["lbuild_n_scored"], f"a2k{K}_logZ_gap": r["lbuild_logZ_gap"]})
    row["cert"] = float(np.nanmin([row["pm_kl_sets"], row["li_support_kl"]]))
    row["a2_minus_cert"] = row["a2k10_kl"] - row["cert"]
    return row


def checks(amvi):
    """L1 every problem has their model (asserted in problems()). L2 our exact log Z = their amvi.exact on the first
    problem of each cell. L3 the listed target's score = the exact log posterior on all 1,024 sets (same problems).
    L4 kl_gamma = a direct sum over the enumeration for a random mixture. L5 the GEMSS-pm refit reproduces sec. 50.63's
    joint KL (results/amvi/stage4/LI2_*.csv) on the first 2 problems of each cell; its KL over sets <= its joint KL."""
    sys.path.insert(0, os.path.join(amvi, "src"))
    from amvi.exact import exact_posterior as li_exact, Model as LiModel
    res = os.path.expanduser("~/Github/Kat-er-ina/gemss_testing/algorithm_comparison/results/amvi/stage4")
    n = sum(1 for _ in problems(amvi, CELLS, range(50)))
    print(f"L1 {n} problems with sigma = tau = 1, omega = 0.5")
    for cell, c, X, y, B, th in problems(amvi, CELLS, [0, 1]):
        ex = em.exact_posterior(X, y, c["sigma"], c["tau"], c["omega"])
        M = ex["masks"].astype(float); lp = ex["logprob"]
        if c["replicate"] == 0:
            d2 = abs(li_exact(LiModel(X, y, c["sigma"], c["tau"], c["omega"]))["logZ"] - ex["logZ"])
            T = al.Target(X, y, c["sigma"], ax.TAU, 5 / X.shape[1])
            sc = np.array([T.score(M[i].astype(int)) for i in range(len(M))])
            d3 = float(np.max(np.abs(sc - logsumexp(sc) - lp)))
            rng = np.random.default_rng(1); a = rng.uniform(size=(3, 10)); lw = np.log(rng.dirichlet(np.ones(3)))
            q = np.exp(lw) @ np.prod(np.where(M[None] == 1, a[:, None], 1 - a[:, None]), axis=2)
            d4 = abs(ax.kl_gamma(a, lw, M, lp) - float(q @ (np.log(q) - lp)))
            print(f"{c['id']}: L2 |log Z diff| {d2:.1e}  L3 max |score diff| {d3:.1e}  L4 {d4:.1e}")
        pm = gemss_pm(X, y, c, ex, B)
        old = {r["id"]: r for r in csv.DictReader(open(os.path.join(res, f"LI2_{cell}.csv")))}[c["id"]]
        d5 = abs(pm["pm_kl_joint"] - float(old["our_mix_kl"]))
        print(f"{c['id']}: L5 joint KL {pm['pm_kl_joint']:.4f} vs sec. 50.63 {float(old['our_mix_kl']):.4f} (diff {d5:.1e}, "
              f"s.e. {pm['pm_kl_joint_se']:.4f}); over sets {pm['pm_kl_sets']:.4f} <= joint: "
              f"{pm['pm_kl_sets'] <= pm['pm_kl_joint'] + 3 * pm['pm_kl_joint_se']}")


def analyze(paths):
    """Rule of sec. 50.105 (fixed before any A2 result): PASS if A2 at K 10 is within 0.02 nats of the certificate or
    below it on >= 245 of 250 problems and never more than 0.1 above. Sanity: A2 at K 1 <= Li et al.'s mean-field
    support_kl + 0.001 on every two-group problem."""
    import pandas as pd
    d = pd.concat([pd.read_csv(f) for f in paths], ignore_index=True)
    print(f"{len(d)} problems; cells {d.groupby('cell').size().to_dict()}")
    over = d[d.a2_minus_cert > 0.02]
    ok1 = (len(d) - len(over) >= 245) and (len(d) == 250); ok2 = d.a2_minus_cert.max() <= 0.1
    print(f"rule: within 0.02 or below the certificate on {len(d) - len(over)} of {len(d)}; largest excess "
          f"{d.a2_minus_cert.max():+.4f} -> {'PASS' if ok1 and ok2 else 'FAIL'}")
    for _, r in over.iterrows():
        print(f"    over: {r['id']} {r['cell']} A2 {r['a2k10_kl']:.4f} cert {r['cert']:.4f} (GEMSS-pm {r['pm_kl_sets']:.4f}, "
              f"Li {r['li_support_kl']:.4f}); best start {r['a2k10_kl_bestexact']:.4f}; comps {r['a2k10_comps']}")
    g2 = d[d.cell.str.startswith("g2")]
    bad = g2[g2.a2k1_kl > g2.mf_support_kl + 1e-3]
    print(f"sanity K 1 <= Li mean field over sets (+0.001): {len(g2) - len(bad)} of {len(g2)}"
          + ("".join(f"\n    {r['id']}: A2 K1 {r['a2k1_kl']:.4f} vs MF {r['mf_support_kl']:.4f}" for _, r in bad.iterrows())))
    cols = dict(a2k10_kl="A2 K10 sets", a2k1_kl="A2 K1 sets", pm_kl_sets="pm sets", li_support_kl="Li sets",
                mf_support_kl="MF sets", li_cond_kl="Li coef part", li_kl="Li total", pm_kl_joint="pm total")
    pd.set_option("display.width", 250)
    print("\nKL (mean per cell)"); print(d.groupby("cell")[list(cols)].mean().rename(columns=cols).round(4))
    print("\nTV and PIP error (mean per cell)")
    print(d.groupby("cell")[["a2k10_tv", "pm_tv", "li_tv", "mf_tv", "a2k10_pip", "pm_pip", "li_pip", "mf_pip"]].mean().round(4))
    print("\nA2 below the certificate / GEMSS-pm / Li (share), live components, seconds (5 starts)")
    print(d.assign(below_cert=d.a2_minus_cert < 0, below_pm=d.a2k10_kl < d.pm_kl_sets,
                   below_li=np.where(d.li_support_kl.notna(), d.a2k10_kl < d.li_support_kl, np.nan))
          .groupby("cell")[["below_cert", "below_pm", "below_li", "a2k10_live", "a2k10_distinct", "li_K", "a2k10_sec",
                            "pm_secs"]].mean().round(3))
    print("\nA2 K10 KL over sets: median / 90th percentile / max per cell")
    print(d.groupby("cell").a2k10_kl.quantile([0.5, 0.9, 1.0]).unstack().round(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--analyze", nargs="+")
    ap.add_argument("--cells", nargs="+", default=list(CELLS))
    ap.add_argument("--reps", type=int, nargs="+", default=list(range(50)))
    ap.add_argument("--amvi", default=AMVI)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.check:
        return checks(a.amvi)
    if a.analyze:
        return analyze(a.analyze)
    rows = []
    for cell, c, X, y, B, th in problems(a.amvi, a.cells, a.reps):
        row = run(cell, c, X, y, B, th); rows.append(row)
        print(f"{c['id']} {cell}: A2 K10 {row['a2k10_kl']:.4f} (K1 {row['a2k1_kl']:.4f}) | GEMSS-pm {row['pm_kl_sets']:.4f}"
              f" | Li {row['li_support_kl']:.4f} | cert gap {row['a2_minus_cert']:+.4f} | {row['a2k10_sec']:.1f}s", flush=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
