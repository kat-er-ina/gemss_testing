"""Claims C1-C5 (CLAIM.md). run_claims.py table3 | diag | beta11 | crime"""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
import pem
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = {10: ([4.22, 8.98, 9.97, 10], [.57, .77, .70, .66], [88, 97, 95, 91]), 50: ([9.26, 33.51, 46.93, 48.77], [.76, .94, .93, .90], [99, 100, 100, 100]),
         100: ([12.03, 59.33, 89.16, 95.7], [.82, .97, .97, .96], [99, 100, 100, 100])}


def one_x(a):
    ix, raw, order, reps, kw = a
    r = np.random.default_rng((2018, ix)); S = np.kron(np.eye(4), np.full((3, 3), 0.9) + 0.1 * np.eye(3))
    X = r.normal(size=(50, 12)) @ np.linalg.cholesky(S).T; b0 = np.tile([1.3, 0, 0], 4); Xs = X if raw else (X - X.mean(0)) / X.std(0)
    out = []
    for t in range(reps):
        q = np.random.default_rng((2018, ix, t)); y = X @ b0 + q.normal(size=50); y = y if raw else y - y.mean()
        m = pem.Model(Xs, y, 0.1, 100.0, omega=kw.get('omega'), b=kw.get('b')); P = np.exp(m.log_post_all()); top = int(P.argmax())
        for K in (10, 50, 100):
            G0 = [int(v @ (1 << np.arange(12))) for v in (q.random((K, 12)) < 0.1).astype(int)]
            for lam in (0, 1, 2, 3):
                G, w, it = pem.particle_em(m, G0, float(lam), order=order, max_sweep=kw.get('max_sweep', 100), split=kw.get('split', True)); u = set(G)
                out.append((ix, t, K, lam, len(u), P[list(u)].sum(), 100 * (top in u), it))
    return out


def table3(raw, order, nx=20, reps=100, tag='', **kw):
    with Pool(8) as pool:
        d = pd.DataFrame(sum(pool.map(one_x, [(i, raw, order, reps, kw) for i in range(nx)], chunksize=1), []), columns="x rep K lam sets share mode it".split())
    d.to_csv(os.path.join(HERE, f"table3{tag}.csv"), index=False)
    g = d.groupby(["x", "K", "lam"])[["sets", "share", "mode"]].mean().reset_index(); res = {"sets": [], "share": []}
    for K in PAPER:
        for lam in range(4):
            h = g[(g.K == K) & (g.lam == lam)]; line = f"K {K} lambda {lam}:"
            for i, c in enumerate(("sets", "share", "mode")):
                v, lo, hi, mean = PAPER[K][i][lam], h[c].min(), h[c].max(), h[c].mean(); e = {"sets": .005, "share": .005, "mode": .5}[c]
                s = "pass" if lo - e <= v <= hi + e else "undecidable" if min(abs(v - lo), abs(v - hi)) <= 0.1 * v else "FAIL"
                line += f"  {c} paper {v} ours {mean:.2f} [{lo:.2f}, {hi:.2f}] {s};"
                if c in res: res[c].append(s)
            print(line)
    for c, n in (("share", "C1"), ("sets", "C2")):
        print(n, pd.Series(res[c]).value_counts().to_dict(), "->", "pass" if res[c].count("pass") >= 10 and "FAIL" not in res[c] else "fail")
    P = g.pivot_table(index=["x", "K"], columns="lam", values="share").reset_index()
    ci = lambda x: f"{x.mean():.3f} +- {2.09 * x.std(ddof=1) / len(x) ** .5:.3f}"
    for K in PAPER: print(f"C3 K {K}: lambda 1 minus 0:", ci((P[P.K == K][1] - P[P.K == K][0])))
    print("C4 K 10: lambda 1 minus 2:", ci(P[P.K == 10][1] - P[P.K == 10][2]), "; 2 minus 3:", ci(P[P.K == 10][2] - P[P.K == 10][3]))


def crime():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "algorithm_comparison", "diagnostics"))
    import public_sets
    raw = pd.read_csv(public_sets.path("uscrime")).drop(columns="rownames").astype(float)
    for tr in ("logged", "not logged"):
        d = raw.copy()
        if tr == "logged":
            for c in d.columns.drop("So"): d[c] = np.log(d[c])
        y = d.pop("y").to_numpy(); X = d.to_numpy(); X = (X - X.mean(0)) / X.std(0); y = y - y.mean()
        for ys in ("y standardised", "y centred"):
            z = y / y.std() if ys == "y standardised" else y; e = z - X @ np.linalg.lstsq(X, z, rcond=None)[0]
            for sn, s2 in (("residual variance", e @ e / (47 - 16)), ("1", 1.0)):
                m = pem.Model(X, z, 0.01, 100.0, sigma2=float(s2)); P = np.exp(m.log_post_all())
                print(f"{tr}, {ys}, sigma2 {sn} ({s2:.3g}):", " | ".join(
                    f"lambda {lam}: {len(set(G))} sets, {P[list(set(G))].sum():.4f} ({it} it)" for lam in (1, 3) for G, w, it in [pem.particle_em(m, [0] * 500, float(lam))]), flush=True)


if __name__ == "__main__":
    if "crime" in sys.argv:
        crime()
    elif "diag" in sys.argv:                                                   # PREDICTION_fewer-sets.md
        for tag, raw, order, kw in (("_D1", True, "feature", {}), ("_D2", False, "particle", {}), ("_D3", False, "feature", dict(max_sweep=1)),
                                    ("_D4", False, "feature", dict(split=False)), ("_D5", True, "feature", dict(omega=0.5))):
            print("\n####", tag); table3(raw, order, tag=tag, **kw)
    elif "beta11" in sys.argv:                                                 # PREDICTION_beta11.md
        table3(False, "feature", tag="_D6", b=1.0)
        r = np.random.default_rng(1); S = np.kron(np.eye(4), np.full((3, 3), 0.9) + 0.1 * np.eye(3)); ends = []
        for t in range(200):
            X = r.normal(size=(50, 12)) @ np.linalg.cholesky(S).T; y = X @ np.tile([1.3, 0, 0], 4) + r.normal(size=50)
            for b in (1.0, 12.0):
                P = np.exp(pem.Model((X - X.mean(0)) / X.std(0), y - y.mean(), 0.1, 100.0, b=b).log_post_all()); ends.append((b, P[0], P[-1], P.max()))
        print(pd.DataFrame(ends, columns="b empty full top".split()).groupby("b").quantile([.1, .5, .9]).round(4).to_string())
    else:
        table3(False, "feature")
