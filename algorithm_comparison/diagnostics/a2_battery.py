"""Plan sec. 50.108 (scale step, part 2): A2's listed build-up on the battery's regression problems at p 220 / 487 > n,
Mai et al.'s model (noise and rate integrated out, prior expected size 5) with the slab tied to the noise or width 1.

Problems  the battery of sec. 50.68 / 50.70: diabetes (n 132, p 220), preterm (n 149, p 487), X standardised (as
          shootout.py), core_padding.semi_reg_labels replicates 1-10 (PVE 0.8, y standardised); noise truth on that
          scale = 1 / sd(y_raw), as a2_exact.design. Replicate r has the labels of the exact problems' seed r.
Fit       a2_listed.l_build (unchanged apart from the first-start fallback of sec. 50.108), K 12, 5 starts from random
          vectors, every search started from the start_size largest entries of its block (--start-size; sec. 50.108's
          change, 5 = the prior's expected size; None = the old start {theta > 0}), start chosen by the listed KL with the final log Z^ (as run_listed); target a2_factorial.FTarget of
          Model(noise int, slab, rate int, m 5). No exact answer exists here.
Readout   the battery's (sec. 50.68): live components = weight >= 0.01 after merging identical ones; solution = features
          with inclusion >= 0.5; union over live solutions; planted found = planted effects with a selected feature at
          |r| >= 0.9 (also exact hits). Posterior noise = E_q[E(sigma^2 | set, y)] over 4,000 draws from q (the method's
          answer); expected size under q; the listed posterior (scores over every set scored, normalised) as a second view.
Records   per start: listed KL, sharpness of the first component; list statistics (largest list, smallest coverage,
          largest mass of q off the list, rounds, 'capped' = build-up steps (all starts) in which some component's list
          held < 0.999 of its mass, i.e. the cap bound); sets scored; seconds.
Usage     a2_battery.py --dataset diabetes --reps 1 2 ... --slab noise --K 12 --start-size 5 --out A2B_x.csv [--n-each 5] [--resume]
          a2_battery.py --analyze <dirs with A2B_*.csv>
"""
import argparse, csv, json, os, sys, time
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2_exact as ax                                       # noqa: E402
import a2_listed as al                                      # noqa: E402
import a2_factorial as af                                   # noqa: E402


def battery(dataset, rep):
    import core_padding as cp
    from d_select import real_data
    from sklearn.preprocessing import StandardScaler
    df, _, _ = real_data(dataset)
    X = np.nan_to_num(StandardScaler().fit_transform(df.values.astype(float)))
    R = np.nan_to_num(np.corrcoef(X, rowvar=False))
    y, eff, b = cp.semi_reg_labels(X, dataset, rep)
    y_raw = X[:, eff] @ b + np.random.default_rng((cp.XCODE[dataset], 50053, rep)).normal(0.0, 1.0, X.shape[0])
    return X, y, 1.0 / float(y_raw.std()), [int(e) for e in eff], R


def readout(z, K, p, R, eff):
    th = z[:K * p].reshape(K, p); ph = z[K * p:]
    alpha = 1 / (1 + np.exp(-th)); lw = ph - logsumexp(ph)
    keep, wt = ax.merge_identical(lw, [alpha])
    live = sorted([(k, w) for k, w in zip(keep, wt) if w >= 0.01], key=lambda x: -x[1])
    sols = [np.flatnonzero(alpha[k] >= 0.5) for k, _ in live]
    union = set().union(*map(set, sols)) if sols else set()
    found = int(sum(any(abs(R[e, j]) >= 0.9 for j in union) for e in eff))
    return alpha, lw, dict(live=len(live), distinct=len({tuple(s) for s in sols}), union=len(union), found=found,
                           found_exact=len(union & set(eff)), size_q=float(np.exp(lw) @ alpha.sum(1)),
                           comps=";".join(f"{w:.3f}:" + "-".join(map(str, s)) for (k, w), s in zip(live, sols)))


def noise_q(alpha, lw, model, rng, S=4000):
    """E_q[E(sigma^2 | set, y)] from S draws of q (component by weight, then independent inclusions)."""
    K, p = alpha.shape; cache = {}; v = np.empty(S)
    ks = rng.choice(K, S, p=np.exp(lw) / np.exp(lw).sum())
    for i, k in enumerate(ks):
        g = (rng.random(p) < alpha[k]).astype(np.uint8); kk = g.tobytes()
        if kk not in cache:
            cache[kk] = model.lik(np.flatnonzero(g))[1]
        v[i] = cache[kk]
    return float(v.mean())


def listed_view(T, model, mass=0.999, cap=20000):
    """The listed posterior: every set scored, normalised. Expected size, noise variance over the sets holding `mass`."""
    keys = list(T.cache); sc = np.fromiter(T.cache.values(), float)
    w = np.exp(sc - logsumexp(sc)); o = np.argsort(-w)
    n = int(min(np.searchsorted(np.cumsum(w[o]), mass) + 1, cap, len(o))); o = o[:n]
    size = sum(w[i] * np.frombuffer(keys[i], np.uint8).sum() for i in o) / w[o].sum()
    v = sum(w[i] * model.lik(np.flatnonzero(np.frombuffer(keys[i], np.uint8)))[1] for i in o) / w[o].sum()
    return float(size), float(v), n, float(w[o[0]])


def run(dataset, rep, K, slab, n_each=5, n_steps=2000, m=5, start_size=None):
    X, y, sigma, eff, R = battery(dataset, rep)
    n, p = X.shape
    model = af.Model(X, y, sigma, "int", slab, "int", m)
    T = af.FTarget(model)
    A = np.abs(R); np.fill_diagonal(A, 0.0)
    rng = np.random.default_rng((50108, rep, len(dataset), K))
    rand = [np.concatenate([rng.normal(0, 2, K * p), np.zeros(K)]) for _ in range(n_each)]
    t0 = time.perf_counter(); res = []
    for i in range(n_each):
        t1 = time.perf_counter()
        F, z, rc = al.l_build(rand[i], K, T, A, np.random.default_rng((50108, rep, len(dataset), K, i)), n_steps,
                              start_size=start_size)
        res.append(dict(F=F, z=z, steps=rc, sec=time.perf_counter() - t1))
    lz = T.logZ()
    for r in res:
        r["F_listed"] = al.listed_kl(r["z"], K, T, lz)
    pick = min(range(n_each), key=lambda j: res[j]["F_listed"])
    alpha, lw, ro = readout(res[pick]["z"], K, p, R, eff)
    nv = noise_q(alpha, lw, model, np.random.default_rng((50108, rep, len(dataset), K, 99)))
    ls, lv, ln, ltop = listed_view(T, model)
    st = [s for r in res for s in r["steps"]]
    row = dict(dataset=dataset, rep=rep, K=K, slab=slab, m_prior=m, start_size=-1 if start_size is None else start_size,
               n=n, p=p, sigma_true=sigma,
               planted="-".join(map(str, eff)), pick=pick, F_listed=res[pick]["F_listed"],
               F_listed_starts=";".join(f"{r['F_listed']:.4f}" for r in res),
               first_sharp=";".join(str(r["steps"][0]["sharp"]) for r in res),
               noise_sd_q=float(np.sqrt(nv)), noise_ratio_q=float(np.sqrt(nv)) / sigma,
               size_listed=ls, noise_ratio_listed=float(np.sqrt(lv)) / sigma, listed_sets_999=ln, listed_top=ltop,
               n_scored=len(T.cache), logZ_hat=lz, n_list_max=max(s["n_list"] for s in st),
               cov_min=min(s["cov"] for s in st), capped=int(sum(s["cov"] < al.TARGET for s in st)),
               left_max=max(s["left"] for s in st),
               left_pick=res[pick]["steps"][-1]["left"], rounds_max=max(s["rounds"] for s in st),
               grew=int(sum(s["grew"] for s in st)), sec=time.perf_counter() - t0,
               sec_starts=";".join(f"{r['sec']:.0f}" for r in res), **ro)
    rec = dict(z=[round(float(v), 6) for v in res[pick]["z"]],
               steps=[[{k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in s.items()}
                       for s in r["steps"]] for r in res])
    return row, rec


REF = {"sparsevb": (3.55, 3.9), "SuSiE": (3.55, 4.4)}                     # sec. 50.69: (planted found, union), means


def analyze(paths):
    """Rule of sec. 50.108 (fixed before any test fit), per slab: PASS if (1) the mean (planted found, union) over the
    20 problems is not dominated by sparsevb (3.55 / 3.9) or SuSiE (3.55 / 4.4) (dominated = found <= theirs and
    union >= theirs, one of them strictly) and (2) the median posterior noise / truth (q) is within [0.67, 1.5] on each
    dataset. Both pass: the tied slab stays the default unless width 1 finds > 0.1 more; only width 1 passes: the
    default at p >= n goes back to the user."""
    import glob
    import pandas as pd
    d = pd.concat([pd.read_csv(f) for p in paths for f in sorted(glob.glob(os.path.join(p, "A2B_*.csv")))], ignore_index=True)
    d = d[d.rep.between(1, 10)]
    print(f"{len(d)} fits: {d.groupby(['slab', 'dataset']).size().to_dict()}")
    pd.set_option("display.width", 250)
    cols = ["found", "found_exact", "union", "live", "distinct", "size_q", "size_listed", "noise_ratio_q", "noise_ratio_listed",
            "left_max", "left_pick", "n_list_max", "capped", "n_scored", "sec"]
    print(d.groupby(["slab", "dataset"])[cols].mean().round(3).to_string())
    verdict = {}
    for sl, g in d.groupby("slab"):
        f, u = g.found.mean(), g.union.mean()
        dom = [k for k, (rf, ru) in REF.items() if f <= rf and u >= ru and (f < rf or u > ru)]
        nr = g.groupby("dataset").noise_ratio_q.median()
        ok1, ok2 = not dom, bool(((nr >= 0.67) & (nr <= 1.5)).all()) and len(nr) == 2
        full = len(g) == 20
        verdict[sl] = ("PASS" if ok1 and ok2 else "FAIL") if full else f"incomplete ({len(g)})"
        print(f"slab {sl}: found {f:.2f}, union {u:.2f} -> dominated by {dom or 'none'}; median noise / truth "
              f"{nr.round(3).to_dict()} -> {verdict[sl]}")
    print("VERDICT", verdict)
    if verdict.get("noise") == "PASS" and verdict.get("one") == "PASS":
        df = d[d.slab == "one"].found.mean() - d[d.slab == "noise"].found.mean()
        print(f"both pass: width 1 finds {df:+.2f} vs tied -> default", "width 1 (> 0.1 more)" if df > 0.1 else "stays tied")
    elif verdict.get("one") == "PASS":
        print("only width 1 passes: the default at p >= n goes back to the user")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", nargs="+")
    ap.add_argument("--dataset", choices=["diabetes", "preterm"])
    ap.add_argument("--reps", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--slab", choices=["noise", "one"])
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--n-each", dest="n_each", type=int, default=5)
    ap.add_argument("--out")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--start-size", dest="start_size", type=int, help="sec. 50.108: searches start from this many largest entries")
    a = ap.parse_args()
    if a.analyze:
        return analyze(a.analyze)
    rows, recs = [], {}
    if a.resume and os.path.exists(a.out):
        rows = list(csv.DictReader(open(a.out)))
        if os.path.exists(a.out[:-4] + ".json"):
            recs = json.load(open(a.out[:-4] + ".json"))
    done = {int(r["rep"]) for r in rows}
    for rep in a.reps:
        if rep in done:
            print(f"rep {rep}: already done", flush=True); continue
        row, rec = run(a.dataset, rep, a.K, a.slab, a.n_each, start_size=a.start_size)
        rows.append(row); recs[str(rep)] = rec
        print(f"{a.dataset} rep {rep} {a.slab} K {a.K}: found {row['found']} union {row['union']} live {row['live']} "
              f"noise/truth {row['noise_ratio_q']:.2f} size_q {row['size_q']:.1f} | listed KL {row['F_listed']:.4f} "
              f"(starts {row['F_listed_starts']}) | left max {row['left_max']:.3f} | {row['sec']:.0f}s", flush=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval=""); w.writeheader(); w.writerows(rows)
        with open(a.out[:-4] + ".json", "w") as f:
            json.dump(recs, f)


if __name__ == "__main__":
    main()
