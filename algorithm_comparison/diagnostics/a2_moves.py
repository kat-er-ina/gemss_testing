"""Plan sec. 50.111: what kind of alternatives the exact posteriors hold, and how A2's components relate to them.

Problems  Mai et al.'s model (a2_factorial: int-noise-int, m 5) on
          planted  diabetes / preterm, 15 and 20 features (groups of 3 / 4), seeds 11-20 (sec. 50.110's problems);
          public   uscrime, college, hitters with their real responses (sec. 50.98).
Exact     the sets holding MASS of the posterior (at most CAP), in decreasing probability. Each set after the first is
          compared with the nearest more probable set (fewest differing features; ties go to the more probable) and
          classified by the move: optional (features only added or only dropped), swap (one out, one in), block
          (features out and in, at least three changing). Shares are weighted by the set's probability.
A2 fits   sec. 50.110's new-start fits (planted, K 2-4) and sec. 50.104's fits (public, int-noise-int, K 2-4): the
          chosen start's live components (weight >= 0.01 after merging identical ones, as ax.support_readout), modal set
          inclusion >= 0.5, heaviest first; each compared with the nearest heavier one (copy = same modal set). Free
          features of a component: inclusion between 0.1 and 0.9.
Usage     (AMVI_RESULTS = the results/amvi folder holding the stored fits)
          a2_moves.py --check
          a2_moves.py --out ../results/amvi/a2_moves/moves.csv [--procs 12]
          a2_moves.py --analyze ../results/amvi/a2_moves/moves.csv
"""
import argparse, csv, json, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import a2_exact as ax                                       # noqa: E402
import a2_factorial as af                                   # noqa: E402

MASS, CAP = 0.9, 2000
COMBO = ("int", "noise", "int")
RES = os.environ.get("AMVI_RESULTS", os.path.join(ROOT, "results", "amvi"))   # stored fits (main checkout)
KINDS = ("optional", "swap", "block")


def classify(S, T):
    """Move from set S to set T (Python sets of feature indices)."""
    r, a = len(S - T), len(T - S)
    if r == 0 and a == 0:
        return "copy"
    if r == 0 or a == 0:
        return "optional"
    if r == 1 and a == 1:
        return "swap"
    return "block"


def nearest_moves(M):
    """M (n, p) 0/1 rows in decreasing probability. For each row i >= 1: index of the nearest earlier row (Hamming;
    ties to the earliest) and the class of the move from it."""
    M = np.asarray(M, np.int8); out = []
    for i in range(1, len(M)):
        d = (M[:i] != M[i]).sum(1); j = int(np.argmin(d))
        out.append((i, j, classify(set(np.flatnonzero(M[j])), set(np.flatnonzero(M[i])))))
    return out


def problem(dataset, seed, gsize):
    pub = dataset in ax.PUBLIC
    Xs, y, sigma, G, cols, rmax = ax.design(dataset, 0 if pub else seed, 1 if pub else gsize)
    m = af.Model(Xs, y, sigma, *COMBO, 5)
    masks, ll, v = af.enumerate_lik(m)
    ex = af.exact(masks, ll, v, Xs.shape[1], COMBO[2], 5)
    return ex, ([] if pub else G)


def fmt(S):
    return "-".join(map(str, sorted(S)))


def exact_row(ex, G):
    lp = ex["logprob"]; order = np.argsort(-lp, kind="stable"); pr = np.exp(lp[order])
    n = int(min(np.searchsorted(np.cumsum(pr), MASS) + 1, CAP, len(pr)))
    M = ex["masks"][order[:n]]; w = pr[:n]
    mv = nearest_moves(M)
    share = {k: 0.0 for k in KINDS}; count = {k: 0 for k in KINDS}; ingrp = 0.0; examples = []
    gid = {j: b for b, B in enumerate(G) for j in B}
    for i, j, c in mv:
        share[c] += w[i]; count[c] += 1
        S, T = set(np.flatnonzero(M[j])), set(np.flatnonzero(M[i]))
        if c == "swap" and G:
            (o,), (a,) = S - T, T - S
            ingrp += w[i] * (gid.get(o) == gid.get(a))
        if c == "block" and len(examples) < 3:
            examples.append(f"{w[i]:.3f}: -{fmt(S - T)} +{fmt(T - S)}")
    alt = float(w[1:].sum())
    return dict(n_sets=n, mass=float(w.sum()), top_prob=float(w[0]), top_set=fmt(np.flatnonzero(M[0])), alt_mass=alt,
                **{f"ex_{k}": share[k] / alt if alt > 0 else np.nan for k in KINDS},
                **{f"ex_n_{k}": count[k] for k in KINDS},
                ex_swap_in_group=ingrp / share["swap"] if share["swap"] > 0 and G else np.nan,
                ex_block_examples=" | ".join(examples))


def a2_row(z, K, p):
    th = np.asarray(z[:K * p]).reshape(K, p); ph = np.asarray(z[K * p:])
    alpha = 1 / (1 + np.exp(-th)); lw = ph - logsumexp(ph)
    keep, wt = ax.merge_identical(lw, [alpha])
    live = sorted([(k, w) for k, w in zip(keep, wt) if w >= 0.01], key=lambda x: -x[1])
    S = [set(np.flatnonzero(alpha[k] >= 0.5)) for k, _ in live]
    share = {k: 0.0 for k in KINDS + ("copy",)}
    for i in range(1, len(live)):
        d = [len(S[j] ^ S[i]) for j in range(i)]; j = int(np.argmin(d))
        share[classify(S[j], S[i])] += live[i][1]
    rest = sum(w for _, w in live[1:])
    free = [int(((alpha[k] > 0.1) & (alpha[k] < 0.9)).sum()) for k, _ in live]
    return dict(live=len(live), a2_rest=rest, **{f"a2_{k}": share[k] / rest if rest > 0 else np.nan for k in share},
                a2_free_mean=float(np.mean(free)), a2_free_max=int(max(free)),
                a2_comps=";".join(f"{w:.3f}:{fmt(s)}" for (_, w), s in zip(live, S)))


def fits_of(dataset, seed, gsize):
    """[(K, z, comps string in the stored CSV)] of the stored A2 fits of one problem."""
    out = []
    if dataset in ax.PUBLIC:
        for K in (2, 3, 4):
            stem = f"A2X_pub_K{K}_{dataset}"
            if not os.path.exists(os.path.join(RES, "a2_factorial", stem + ".csv")):
                stem += "_int"
            rows = [r for r in csv.DictReader(open(os.path.join(RES, "a2_factorial", stem + ".csv"))) if r["combo"] == af.name(COMBO)]
            js = json.load(open(os.path.join(RES, "a2_factorial", stem + ".json")))
            r = rows[0]; res = js[r["seed"]][af.name(COMBO)]["lbuild"]
            out.append((K, res[int(r["lbuild_pick"])]["z"], r["lbuild_comps"]))
    else:
        for K in (2, 3, 4):
            stem = os.path.join(RES, "a2_startcheck", f"A2S_g{gsize}_K{K}_{dataset}")
            rows = [r for r in csv.DictReader(open(stem + ".csv")) if int(r["seed"]) == seed]
            res = json.load(open(stem + ".json"))[str(seed)][af.name(COMBO)]["lbuild"]
            out.append((K, res[int(rows[0]["lbuild_pick"])]["z"], rows[0]["lbuild_comps"]))
    return out


def run_one(args):
    dataset, seed, gsize = args
    t0 = time.perf_counter()
    ex, G = problem(dataset, seed, gsize)
    p = ex["masks"].shape[1]
    fam = "public" if dataset in ax.PUBLIC else f"planted{p}"
    base = dict(family=fam, dataset=dataset, seed=seed, p=p, **exact_row(ex, G))
    rows = []
    for K, z, comps in fits_of(dataset, seed, gsize):
        r = dict(base, K=K, **a2_row(z, K, p)); r["comps_match"] = r["a2_comps"] == comps
        rows.append(r)
    print(f"{dataset} seed {seed} p {p}: {base['n_sets']} sets ({base['mass']:.3f}), optional {base['ex_optional']:.2f} "
          f"swap {base['ex_swap']:.2f} block {base['ex_block']:.2f} | {time.perf_counter() - t0:.0f}s", flush=True)
    return rows


def checks():
    ok = {}
    cases = [({1, 2, 3, 4, 5}, {1, 2, 3, 4, 6}, "swap"), ({1, 2, 3, 4, 5}, {1, 2, 3, 4, 6, 7}, "block"),
             ({1, 2, 3}, {1, 2, 3, 9}, "optional"), ({1, 2, 3}, {1}, "optional"), ({1, 2}, {3, 4}, "block"),
             ({1}, {1}, "copy")]
    ok["C1"] = all(classify(S, T) == c for S, T, c in cases)
    M = np.array([[1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 0, 1, 1, 1], [1, 1, 0, 0, 1]])
    mv = nearest_moves(M)
    ok["C1"] &= mv == [(1, 0, "swap"), (2, 1, "block"), (3, 0, "optional")]
    print(f"C1 move classes on hand cases -> {'pass' if ok['C1'] else 'FAIL'}")
    ex, G = problem("diabetes", 11, 3)
    ref = [r for r in csv.DictReader(open(os.path.join(RES, "a2_startcheck", "A2S_g3_K3_diabetes.csv"))) if r["seed"] == "11"][0]
    top = fmt(np.flatnonzero(ex["masks"][int(np.argmax(ex["logprob"]))]))
    ok["C2"] = top == ref["top_set"] and abs(float(np.exp(ex["logprob"].max())) - float(ref["top_prob"])) < 1e-9
    print(f"C2 exact posterior reproduces sec. 50.110 (diabetes 11, 15 features): top {top} vs {ref['top_set']}, "
          f"{np.exp(ex['logprob'].max()):.6f} vs {float(ref['top_prob']):.6f} -> {'pass' if ok['C2'] else 'FAIL'}")
    bad = 0
    for ds, s, g in (("diabetes", 11, 3), ("preterm", 12, 4), ("hitters", 0, 1)):
        for K, z, comps in fits_of(ds, s, g):
            p = (len(z) - K) // K
            bad += a2_row(z, K, p)["a2_comps"] != comps
    ok["C3"] = bad == 0
    print(f"C3 live components rebuilt from the stored logits = stored readout: {9 - bad}/9 -> {'pass' if ok['C3'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


def analyze(path):
    rows = list(csv.DictReader(open(path)))
    f = lambda r, k: float(r[k]) if r[k] not in ("", "nan") else np.nan
    probs = {}
    for r in rows:
        probs.setdefault((r["family"], r["dataset"], r["seed"]), r)
    groups = {}
    for (fam, ds, _), r in probs.items():
        groups.setdefault(fam, []).append(r)
        if fam == "public":
            groups.setdefault(ds, []).append(r)
    print("Exact posteriors (shares of the alternative mass, mean over problems)")
    print(f"{'family':12s} {'n':>3s} {'sets':>6s} {'mass':>5s} {'top':>5s} {'optional':>8s} {'swap':>6s} {'block':>6s} "
          f"{'block/(swap+block)':>18s} {'swap in group':>13s}")
    for g, rs in groups.items():
        sw = np.array([f(r, "ex_swap") for r in rs]); bl = np.array([f(r, "ex_block") for r in rs])
        nb = np.nansum(bl) / (np.nansum(sw) + np.nansum(bl)) if np.nansum(sw) + np.nansum(bl) > 0 else np.nan
        print(f"{g:12s} {len(rs):3d} {np.mean([f(r, 'n_sets') for r in rs]):6.0f} {np.mean([f(r, 'mass') for r in rs]):5.2f} "
              f"{np.mean([f(r, 'top_prob') for r in rs]):5.2f} {np.nanmean([f(r, 'ex_optional') for r in rs]):8.2f} "
              f"{np.nanmean(sw):6.2f} {np.nanmean(bl):6.2f} {nb:18.2f} {np.nanmean([f(r, 'ex_swap_in_group') for r in rs]):13.2f}")
    print("\nA2 components (shares of the weight outside the heaviest component, mean over fits)")
    print(f"{'family':12s} {'K':>2s} {'fits':>4s} {'live':>5s} {'optional':>8s} {'swap':>6s} {'block':>6s} {'copy':>6s} "
          f"{'free mean':>9s} {'free max':>8s} {'readout ok':>10s}")
    for g in groups:
        for K in ("2", "3", "4"):
            rs = [r for r in rows if r["K"] == K and (r["family"] == g or r["dataset"] == g)]
            if not rs:
                continue
            print(f"{g:12s} {K:>2s} {len(rs):4d} {np.mean([f(r, 'live') for r in rs]):5.2f} "
                  + " ".join(f"{np.nanmean([f(r, 'a2_' + k) for r in rs]):{w}.2f}" for k, w in
                             (("optional", 8), ("swap", 6), ("block", 6), ("copy", 6)))
                  + f" {np.mean([f(r, 'a2_free_mean') for r in rs]):9.2f} {np.mean([f(r, 'a2_free_max') for r in rs]):8.2f}"
                  + f" {sum(r['comps_match'] == 'True' for r in rs):>6d}/{len(rs)}")
    print("\nBlock examples (public sets)")
    for (fam, ds, _), r in probs.items():
        if fam == "public":
            print(f"  {ds}: top {r['top_set']} ({float(r['top_prob']):.3f}); {r['ex_block_examples']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--analyze")
    a = ap.parse_args()
    if a.check:
        checks(); return
    if a.analyze:
        analyze(a.analyze); return
    jobs = [(ds, s, g) for g in (3, 4) for ds in ("diabetes", "preterm") for s in range(11, 21)]
    jobs += [(ds, 0, 1) for ds in ax.PUBLIC]
    jobs.sort(key=lambda j: -j[2])                                      # the 20-feature enumerations first
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = []
    with Pool(a.procs) as pool:
        for rs in pool.imap_unordered(run_one, jobs):                   # written after every problem
            rows += rs
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with open(a.out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
