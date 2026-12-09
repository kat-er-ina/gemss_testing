"""Plan sec. 50.60, option C stage 4, first check: our explicit-inclusion mixture fit against Li et al.'s fitted
mixtures on their 250 exact-reference datasets at p = 10.

Data   Li et al.'s results/datasets.json, regenerated with their generator (amvi.data, their clone b8341d8, run not
       vendored): one group (rho 0.7, 0.9) and two groups (rho 0.7, 0.9, 0.99), 50 each; n 80; sigma = tau = 1,
       omega = 5/p fixed.
Fit    explicit_mix.ExplicitMixture, K = 10, screened starts (30 forced sweeps), 300 iterations, S = 256 draws per
       overlap estimate, rho = 0.5 / (1 + t / 30). Also our K = 1 fit (same code, uncoupled; information only).
Exact  our enumeration of 1,024 supports; log Z checked against their amvi.exact on the first 5 datasets.
Rows   KL = L(Q) + log Z (J on 16,384 fresh draws per component) with its s.e.; grouped support TV (the 3 or 6
       grouped predictors); PIP error (mean over all p); number of distinct supports with weight >= 0.01; seconds;
       their saved KL / TV / PIP error for mean field and their mixture.
Start  --start ms (sec. 50.62): component 1 from the best of 10 uncoupled single fits; the others screened.
Usage  stage4_li_check.py --cells g1_0.7 g1_0.9 g2_0.7 g2_0.9 g2_0.99 --out x.csv [--amvi .../src] [--reps 0..49]
"""
import argparse, csv, json, os, sys, time
from itertools import product
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "wrappers"))
import explicit_mix as em                                  # noqa: E402


def block_exact(ex, B):
    pats = np.array(list(product([0, 1], repeat=len(B))))
    sub = ex["masks"][:, B]
    pr = np.exp(ex["logprob"])
    out = np.zeros(len(pats))
    code = sub @ (2 ** np.arange(len(B))[::-1])
    np.add.at(out, code, pr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--reps", type=int, nargs="+", default=list(range(50)))
    ap.add_argument("--amvi", default=os.path.expanduser("~/Github/Kat-er-ina/adaptive-mixture-spike-slab"))
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--n-iter", type=int, default=300)
    ap.add_argument("--S", type=int, default=256)
    ap.add_argument("--start", default="screened", choices=["screened", "ms"],
                    help="ms: component 1 from the best of 10 uncoupled single fits (sec. 50.62), others screened")
    ap.add_argument("--engine", default="auto", choices=["auto", "numba", "python"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.amvi, "src"))
    from amvi.data import make_one_triplet, make_two_triplets
    from amvi.exact import exact_posterior as li_exact, Model as LiModel
    cfgs = json.load(open(os.path.join(a.amvi, "results", "datasets.json")))
    rec1 = {r["id"]: r for r in json.load(open(os.path.join(a.amvi, "results", "one_triplet", "records.json")))}
    rec2 = {}
    for r in csv.DictReader(open(os.path.join(a.amvi, "results", "two_triplets", "records.csv"))):
        rec2[(r["dataset"], r["method"])] = r
    rows, nchk = [], 0
    for cell in a.cells:
        g, rho = cell.split("_"); rho = float(rho)
        for c in cfgs:
            if c["p"] != 10 or c["rho"] != rho or ("groups" in c) != (g == "g2") or c["replicate"] not in a.reps:
                continue
            if g == "g1":
                X, y, beta, _, block = make_one_triplet(c); B = sorted(int(b) for b in block)
                r = rec1[c["id"]]["methods"]
                theirs = dict(mf_kl=r["MFVI"]["kl"], li_kl=r["Mixture"]["kl"], mf_tv=r["MFVI"]["tv"],
                              li_tv=r["Mixture"]["tv"], mf_pip=r["MFVI"]["pip"], li_pip=r["Mixture"]["pip"])
            else:
                d = make_two_triplets(c); X, y = d["x"], d["y"]; B = sorted(int(b) for b in d["groups"].ravel())
                rb, ro = rec2[(c["id"], "baseline")], rec2[(c["id"], "original")]
                theirs = dict(mf_kl=float(rb["posterior_kl"]), li_kl=float(ro["posterior_kl"]),
                              mf_tv=float(rb["group_union_tv"]), li_tv=float(ro["group_union_tv"]),
                              mf_pip=float(rb["pip_mae"]), li_pip=float(ro["pip_mae"]), li_K=int(ro["components"]))
            ex = em.exact_posterior(X, y, c["sigma"], c["tau"], c["omega"])
            chk = np.nan
            if nchk < 5:
                chk = abs(li_exact(LiModel(X, y, c["sigma"], c["tau"], c["omega"]))["logZ"] - ex["logZ"]); nchk += 1
            bex = block_exact(ex, B)
            out = dict(id=c["id"], groups=g, rho=rho, rep=c["replicate"], logZ_check=chk, **theirs)
            for tag, K in (("mf", 1), ("mix", a.K)):
                t0 = time.perf_counter()
                m = em.ExplicitMixture(X, y, K=K, sigma=c["sigma"], tau=c["tau"], omega=c["omega"],
                                       seed=c["numerical_seed"], engine=a.engine)
                m.init_screened(sweeps=30)
                if a.start == "ms":
                    out[f"our_{tag}_start_L"] = m.meanfield_multistart(0)
                m.fit(n_iter=a.n_iter if K > 1 else 200, S=a.S, coupled=K > 1)
                secs = time.perf_counter() - t0
                L, se = m.objective(S=16384)
                bq, _ = m.block_probs(B)
                sols = [s for s in m.solutions() if s[1] >= 0.01]
                out.update({f"our_{tag}_kl": L + ex["logZ"], f"our_{tag}_kl_se": se,
                            f"our_{tag}_tv": 0.5 * np.abs(bq - bex).sum(),
                            f"our_{tag}_pip": float(np.mean(np.abs(m.pip() - ex["pip"]))),
                            f"our_{tag}_nsol": len(sols), f"our_{tag}_secs": secs})
            rows.append(out)
            print(f"{c['id']}: KL ours {out['our_mix_kl']:.4f} (MF {out['our_mf_kl']:.4f}) | Li mixture "
                  f"{out['li_kl']:.4f} (MF {out['mf_kl']:.4f}) | sols {out['our_mix_nsol']} | "
                  f"{out['our_mix_secs']:.1f}s", flush=True)
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
                w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
