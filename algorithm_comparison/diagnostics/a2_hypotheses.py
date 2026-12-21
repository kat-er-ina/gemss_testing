"""Plan sec. 50.114: hypotheses read off A2's fit by post-processing (user, 2026-12-21: "agreed, focus on the
post-processing. Prepare the brief", then "go").

Hypothesis  a local mode of the posterior over sets: a set more probable than every neighbour (one feature added or
            dropped). Every other set belongs to the mode reached by moving to its most probable neighbour while that is
            more probable (steepest ascent). Probability of a hypothesis = posterior mass of the sets that reach it.
            Major: probability >= 0.05.
Exact       the definition on the full enumeration (Mai et al.'s model, a2_factorial int-noise-int, m 5).
Readout     A2 supplies the sets: the union of its components' lists (a2_listed.list_mixture on the stored parameters:
            0.999 of each component's mass, cap 5000, single flips), plus the sets on the ascent paths. Every neighbour of
            a visited set is scored (here looked up in the enumeration: the same numbers), so a reported mode is a true
            local mode. Probabilities are normalised over the supplied sets. Touched = sets whose score was needed.
Reference   responsibility regions: each supplied set to the component with the largest pi_k q_k(set), labelled by the
            component's modal set; region probability normalised over the supplied sets.
Rule        a fit passes if every hypothesis major in the exact posterior or in the readout is within 0.02 of its exact
            probability (missed = 0). PASS per size: at least 54 of 60 fits (the chosen start of each stored fit).
Usage       (AMVI_RESULTS = the results/amvi folder holding the stored fits)
            a2_hypotheses.py --check
            a2_hypotheses.py --out ../results/amvi/a2_hypotheses/hyp.csv [--procs 8] [--only diabetes:13:3 ...]
            a2_hypotheses.py --analyze ../results/amvi/a2_hypotheses/hyp.csv
"""
import argparse, csv, os, sys, time
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2_exact as ax                                       # noqa: E402
import a2_listed as al                                      # noqa: E402
import a2_disjoint as dj                                    # noqa: E402  (prep, a2_ref, JOBS, RES)

MAJOR, MINOR, TOL, HOLD = 0.05, 0.01, 0.02, 0.2
KEEP, BIG = 1e-4, 0.10                                     # sec. 50.116: hypotheses kept; a missed one this large fails


# ------------------------------------------------------------------------------------------------ exact hypotheses
def codes_of(masks):
    return masks.astype(np.int64) @ (np.int64(1) << np.arange(masks.shape[1], dtype=np.int64))


def by_code(ex):
    """log posterior indexed by the set's code (bit j = feature j)."""
    p = ex["masks"].shape[1]
    lp = np.full(2 ** p, -np.inf); lp[codes_of(ex["masks"])] = ex["logprob"]
    assert np.isfinite(lp).all(), "the enumeration must hold every set"
    return lp


def ascend_all(lp):
    """Steepest-ascent pointer of every set and its mode (pointer jumping). lp indexed by code."""
    n = len(lp); p = int(np.log2(n)); c = np.arange(n, dtype=np.int64)
    best, arg = lp.copy(), c.copy()
    for j in range(p):
        nb = c ^ (1 << j); v = lp[nb]; up = v > best
        best[up] = v[up]; arg[up] = nb[up]
    root = arg.copy()
    while True:
        nxt = root[root]
        if np.array_equal(nxt, root):
            return arg, root
        root = nxt


def exact_hyp(lp):
    """dict mode code -> probability, and the root of every set."""
    _, root = ascend_all(lp)
    mass = np.bincount(root, weights=np.exp(lp - logsumexp(lp)), minlength=len(lp))
    modes = np.flatnonzero(mass > 0)
    return {int(m): float(mass[m]) for m in modes}, root


# ------------------------------------------------------------------------------------------------ readout
def readout(lp, U0, p):
    """Steepest ascent from the supplied sets U0 (codes), scoring every neighbour of a visited set (lookup in lp).
    Returns dict mode -> probability normalised over U = U0 + ascent paths, the root of every set of U, and touched."""
    parent = {}; touched = set()
    frontier = np.unique(np.asarray(U0, np.int64))
    bits = np.int64(1) << np.arange(p, dtype=np.int64)
    while len(frontier):
        nb = frontier[:, None] ^ bits[None, :]
        v = lp[nb]; j = np.argmax(v, axis=1); vb = v[np.arange(len(frontier)), j]
        up = vb > lp[frontier]
        nxt = np.where(up, nb[np.arange(len(frontier)), j], frontier)
        touched.update(frontier.tolist()); touched.update(nb.ravel().tolist())
        for a, b in zip(frontier.tolist(), nxt.tolist()):
            parent[a] = b
        frontier = np.unique(nxt[up]); frontier = frontier[[f not in parent for f in frontier.tolist()]]
    U = np.fromiter(parent.keys(), np.int64)
    root = {}
    for u in U.tolist():
        path = [u]
        while parent[path[-1]] != path[-1] and path[-1] not in root:
            path.append(parent[path[-1]])
        r = root.get(path[-1], path[-1])
        for q in path:
            root[q] = r
    w = np.exp(lp[U] - logsumexp(lp[U]))
    hyp = {}
    for u, wu in zip(U.tolist(), w):
        hyp[root[u]] = hyp.get(root[u], 0.0) + float(wu)
    return hyp, root, U, len(touched)


def fit_error(ex_h, ro_h):
    """Largest |readout - exact| over hypotheses major in either (missed = 0), and the missed major exact ones."""
    keys = {m for m, v in ex_h.items() if v >= MAJOR} | {m for m, v in ro_h.items() if v >= MAJOR}
    err = max((abs(ro_h.get(m, 0.0) - ex_h.get(m, 0.0)) for m in keys), default=0.0)
    missed = [m for m, v in ex_h.items() if v >= MAJOR and m not in ro_h]
    return err, missed


def responsibility(z, K, p, lp, U):
    """Responsibility regions over U: dict modal-set code of the component -> probability."""
    th = z[:K * p].reshape(K, p); ph = z[K * p:]; lpi = ph - logsumexp(ph)
    M = ((U[:, None] >> np.arange(p)) & 1).astype(float)
    lqk = M @ (-np.logaddexp(0, -th)).T + (1 - M) @ (-np.logaddexp(0, th)).T + lpi
    k = np.argmax(lqk, axis=1)
    lab = codes_of((th > 0).astype(np.uint8))
    w = np.exp(lp[U] - logsumexp(lp[U])); out = {}
    for kk, wu in zip(k, w):
        out[int(lab[kk])] = out.get(int(lab[kk]), 0.0) + float(wu)
    return out


def boxes(z, K, p, root_ex, ex_h):
    """Per live component (weight >= 0.01): how many major exact hypotheses hold >= HOLD of its listed mass; per major
    hypothesis: how many components."""
    th = z[:K * p].reshape(K, p); ph = z[K * p:]; w = np.exp(ph - logsumexp(ph))
    major = {m for m, v in ex_h.items() if v >= MAJOR}
    per_comp, per_hyp = [], {m: 0 for m in major}
    for k in range(K):
        if w[k] < 0.01:
            continue
        m, _, _ = al.list_component(th[k])
        c = codes_of(m); g = m.astype(float)
        lq = g @ (-np.logaddexp(0, -th[k])) + (1 - g) @ (-np.logaddexp(0, th[k])); q = np.exp(lq - logsumexp(lq))
        held = {}
        for r, qq in zip(root_ex[c].tolist(), q):
            held[r] = held.get(r, 0.0) + float(qq)
        hold = [h for h in major if held.get(h, 0.0) >= HOLD]
        per_comp.append(len(hold))
        for h in hold:
            per_hyp[h] += 1
    return per_comp, per_hyp


def fmt(code, p):
    return "-".join(str(j) for j in range(p) if (code >> j) & 1)


def agreement(xs):
    n = len(xs); pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return sum(xs[i] == xs[j] for i, j in pairs) / len(pairs)


# ------------------------------------------------------------------------------------------------ runs
def run_one(job):
    dataset, seed, gsize = job
    t0 = time.perf_counter()
    prob = dj.prep(dataset, seed, gsize); p = prob["p"]; ex = prob["ex"]
    lp = by_code(ex); ex_h, root_ex = exact_hyp(lp)
    nmaj = sum(v >= MAJOR for v in ex_h.values()); nmin = sum(v >= MINOR for v in ex_h.values())
    fam = "public" if dataset in ax.PUBLIC else f"planted{p}"
    out = []
    for K in (2, 3, 4):
        ref, zs = dj.a2_ref(dataset, seed, gsize, K); pick = int(ref["lbuild_pick"])
        per = []
        for i, z in enumerate(zs):
            keys, _ = al.list_mixture(z, K, p)
            U0 = codes_of(np.array(list(keys.values())))
            ro_h, root, U, nt = readout(lp, U0, p)
            err, missed = fit_error(ex_h, ro_h)
            reg = responsibility(z, K, p, lp, U)
            per.append(dict(err=err, missed=missed, ro=ro_h, reg=reg, nU0=len(U0), nU=len(U), touched=nt,
                            exmass=float(np.exp(logsumexp(lp[U])))))
        P = per[pick]
        pc, ph = boxes(zs[pick], K, p, root_ex, ex_h)
        maj = lambda h: frozenset(m for m, v in h.items() if v >= MAJOR)
        row = dict(family=fam, dataset=dataset, seed=seed, K=K, p=p, ex_n_major=nmaj, ex_n_minor=nmin,
                   ex_major=";".join(f"{v:.3f}:{fmt(m, p)}" for m, v in sorted(ex_h.items(), key=lambda x: -x[1]) if v >= MAJOR),
                   err=P["err"], ok=int(P["err"] <= TOL), n_missed=len(P["missed"]),
                   missed_mass=sum(ex_h[m] for m in P["missed"]),
                   ro_major=";".join(f"{v:.3f}:{fmt(m, p)}" for m, v in sorted(P["ro"].items(), key=lambda x: -x[1]) if v >= MAJOR),
                   ok_starts=sum(q["err"] <= TOL for q in per), err_starts=";".join(f"{q['err']:.3f}" for q in per),
                   agree_hyp=agreement([maj(q["ro"]) for q in per]),
                   agree_reg=agreement([maj(q["reg"]) for q in per]),
                   spread=max((abs(per[i]["ro"].get(m, 0.0) - per[j]["ro"].get(m, 0.0))
                              for i in range(len(per)) for j in range(i + 1, len(per))
                              for m in maj(per[i]["ro"]) | maj(per[j]["ro"])), default=0.0),
                   comps_live=len(pc), comps_two=sum(c >= 2 for c in pc), comps_none=sum(c == 0 for c in pc),
                   hyp_comps=";".join(f"{fmt(m, p)}:{c}" for m, c in ph.items()),
                   hyp_nocomp=sum(c == 0 for c in ph.values()), hyp_multi=sum(c >= 2 for c in ph.values()),
                   nU0=P["nU0"], nU=P["nU"], touched=P["touched"], U_exmass=P["exmass"],
                   a2_kl=float(ref["lbuild_kl"]), a2_comps=ref["lbuild_comps"],
                   ex_all=";".join(f"{v:.5f}:{fmt(m, p)}" for m, v in sorted(ex_h.items(), key=lambda x: -x[1]) if v >= KEEP),
                   ro_all=";".join(f"{v:.5f}:{fmt(m, p)}" for m, v in sorted(P["ro"].items(), key=lambda x: -x[1]) if v >= KEEP))
        out.append(row)
        print(f"{dataset} {seed} p {p} K {K}: exact major {nmaj} | err {row['err']:.3f} ({'ok' if row['ok'] else 'FAIL'}), "
              f"missed {row['n_missed']} ({row['missed_mass']:.3f}) | starts ok {row['ok_starts']}/5 | agree hyp "
              f"{row['agree_hyp']:.1f} reg {row['agree_reg']:.1f} | boxes with two {row['comps_two']}/{row['comps_live']} | "
              f"touched {nt} | {time.perf_counter() - t0:.0f}s", flush=True)
    return out


def analyze(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    fl = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
    verdict = {}
    a2_agree = {}
    cmp = os.path.join(dj.RES, "a2_disjoint", "compare.csv")
    if os.path.exists(cmp):
        for r in csv.DictReader(open(cmp)):
            a2_agree[(r["dataset"], int(r["seed"]), int(r["p"]), int(r["K"]))] = float(r["a_agree_sets"])
    for fam in ("planted15", "planted20", "public"):
        R = [r for r in rows if r["family"] == fam]
        if not R:
            continue
        n_ok = int(sum(r["ok"] for r in R))
        if fam != "public":
            verdict[fam] = "PASS" if n_ok >= 54 and len(R) == 60 else "FAIL"
        print(f"==== {fam}: {len(R)} fits; within {TOL} in {n_ok} (K " +
              str({int(K): int(sum(r['ok'] for r in R if r['K'] == K)) for K in (2, 3, 4)}) +
              f"); starts within {TOL}: {int(sum(r['ok_starts'] for r in R))} of {5 * len(R)}"
              + (f" -> {verdict[fam]}" if fam in verdict else ""))
        print(f"  exact major hypotheses per problem: mean {fl([r['ex_n_major'] for r in R if r['K'] == 2]):.2f}, "
              f"range {int(min(r['ex_n_major'] for r in R))}-{int(max(r['ex_n_major'] for r in R))}; at >= {MINOR}: "
              f"mean {fl([r['ex_n_minor'] for r in R if r['K'] == 2]):.2f}")
        for K in (2, 3, 4):
            S = [r for r in R if r["K"] == K]
            a2a = [a2_agree.get((r["dataset"], int(r["seed"]), int(r["p"]), int(K))) for r in S]
            a2a = [x for x in a2a if x is not None]
            print(f"  K {K}: err median {np.median([r['err'] for r in S]):.3f} max {max(r['err'] for r in S):.3f}; missed "
                  f"{int(sum(r['n_missed'] for r in S))} (mass {sum(r['missed_mass'] for r in S):.2f}) | agreement: "
                  f"hypotheses {fl([r['agree_hyp'] for r in S]):.2f}, regions {fl([r['agree_reg'] for r in S]):.2f}, A2 "
                  f"modal sets {fl(a2a):.2f}; spread max {max(r['spread'] for r in S):.3f} | components holding two "
                  f"{int(sum(r['comps_two'] for r in S))} of {int(sum(r['comps_live'] for r in S))}, none "
                  f"{int(sum(r['comps_none'] for r in S))}; hypotheses in >= 2 components {int(sum(r['hyp_multi'] for r in S))}"
                  f", in none {int(sum(r['hyp_nocomp'] for r in S))} | supplied {np.median([r['nU0'] for r in S]):.0f}, "
                  f"touched {np.median([r['touched'] for r in S]):.0f} (median)")
        for r in sorted(R, key=lambda r: -r["err"]):
            if not r["ok"]:
                print(f"    fail {r['dataset']} {int(r['seed'])} K {int(r['K'])}: err {r['err']:.3f}, missed "
                      f"{int(r['n_missed'])} ({r['missed_mass']:.3f}); exact {r['ex_major']} | readout {r['ro_major']} | "
                      f"A2 KL {r['a2_kl']:.3f}")
    print("VERDICT", verdict)


# ------------------------------------------------------------------------------------------------ K rule (sec. 50.116)
def parse_all(s):
    return {x.split(":")[1]: float(x.split(":")[0]) for x in str(s).split(";") if x}


def change(a, b):
    """Largest change of a hypothesis's probability between two readouts (a missing one counts as 0)."""
    return max((abs(a.get(h, 0.0) - b.get(h, 0.0)) for h in set(a) | set(b)), default=0.0)


def krule(path):
    """Stop at the smallest K in {2, 3} whose readout changes no hypothesis by more than TOL at K + 1; else undecided.
    PASS (on the 40 planted problems) if at least 90 % of the stops are within TOL of exact (sec. 50.114's error) and no
    stop misses an exact hypothesis of BIG or more."""
    rows = list(csv.DictReader(open(path)))
    probs = {}
    for r in rows:
        probs.setdefault((r["family"], r["dataset"], int(r["seed"]), int(r["p"])), {})[int(r["K"])] = r
    out = []
    for (fam, ds, seed, p), R in sorted(probs.items()):
        ro = {K: parse_all(R[K]["ro_all"]) for K in R}; ex = parse_all(R[2]["ex_all"])
        d23, d34 = change(ro[2], ro[3]), change(ro[3], ro[4])
        k = 2 if d23 <= TOL else 3 if d34 <= TOL else None
        q = dict(fam=fam, ds=ds, seed=seed, p=p, n_major=int(R[2]["ex_n_major"]), d23=d23, d34=d34, k=k,
                 silent2=int(R[2]["n_missed"]) > 0 and len([x for x in R[2]["ro_major"].split(";") if x]) <= 2)
        if k:
            q["err"] = float(R[k]["err"]); q["ok"] = q["err"] <= TOL
            q["missed_big"] = [h for h, v in ex.items() if v >= BIG and h not in ro[k]]
            q["ex"] = R[k]["ex_major"]; q["ro"] = R[k]["ro_major"]
        out.append(q)
    verdict = None
    for name, sel in (("planted15", lambda q: q["fam"] == "planted15"), ("planted20", lambda q: q["fam"] == "planted20"),
                      ("planted (rule)", lambda q: q["fam"] != "public"), ("public", lambda q: q["fam"] == "public")):
        S = [q for q in out if sel(q)]; st = [q for q in S if q["k"]]
        acc = sum(q["ok"] for q in st); big = [q for q in st if q["missed_big"]]
        print(f"==== {name}: {len(S)} problems; stop at K 2: {sum(q['k'] == 2 for q in S)}, K 3: {sum(q['k'] == 3 for q in S)}, "
              f"undecided: {sum(q['k'] is None for q in S)}; stops within {TOL} of exact: {acc} of {len(st)}; stops missing a "
              f"hypothesis >= {BIG}: {len(big)}")
        tab = {}
        for q in S:
            tab.setdefault(q["n_major"], []).append("u" if q["k"] is None else str(q["k"]) + ("" if q["ok"] else "!"))
        print("  chosen K by number of major exact hypotheses (u = undecided, ! = stop not within tolerance): " +
              "; ".join(f"{n}: {' '.join(sorted(v))}" for n, v in sorted(tab.items())))
        if name == "planted (rule)":
            verdict = "PASS" if st and acc >= 0.9 * len(st) and not big else "FAIL"
    print("  silent misses at K 2 (missed a hypothesis, reported <= 2): " +
          "; ".join(f"{q['ds']} {q['seed']} p{q['p']} -> {'not caught (stopped at 2)' if q['k'] == 2 else 'caught'}"
                    for q in out if q["silent2"]))
    for q in out:
        if q["k"] and (not q["ok"] or q["missed_big"]):
            print(f"  false stop {q['ds']} {q['seed']} p{q['p']} at K {q['k']} (change K2-3 {q['d23']:.3f}, K3-4 {q['d34']:.3f}): "
                  f"err {q['err']:.3f}, missed >= {BIG}: {q['missed_big']} | exact {q['ex']} | readout {q['ro']}")
    for q in out:
        if q["k"] is None:
            print(f"  undecided {q['ds']} {q['seed']} p{q['p']} ({q['n_major']} major): change K2-3 {q['d23']:.3f}, K3-4 {q['d34']:.3f}")
    print("VERDICT", verdict)


# ------------------------------------------------------------------------------------------------ checks
def checks():
    ok = {}
    P = np.array([0.0323, 0.3969, 0.3157, 0.2551])          # tutorial toy: codes 0 = {}, 1 = {1}, 2 = {2}, 3 = {1,2}
    h, _ = exact_hyp(np.log(P))
    ok["H1"] = sorted(h) == [1, 2] and abs(h[1] - (0.0323 + 0.3969 + 0.2551) / P.sum()) < 1e-12
    print(f"H1 tutorial toy: hypotheses {{1}} {h.get(1, 0):.4f}, {{2}} {h.get(2, 0):.4f} (expected 0.6843, 0.3157) -> "
          f"{'pass' if ok['H1'] else 'FAIL'}")
    prob = dj.prep("diabetes", 11, 3); p = prob["p"]; lp = by_code(prob["ex"])
    ex_h, root_ex = exact_hyp(lp)
    ro_h, root, U, nt = readout(lp, np.arange(2 ** p), p)
    d = max(abs(ro_h.get(m, 0) - ex_h.get(m, 0)) for m in set(ex_h) | set(ro_h))
    same_root = all(root[u] == root_ex[u] for u in range(2 ** p))
    ok["H2"] = d < 1e-10 and same_root and len(U) == 2 ** p
    print(f"H2 every set supplied (diabetes 11, {p} features): {len(ex_h)} hypotheses, max |diff| {d:.1e}, roots equal "
          f"{same_root} -> {'pass' if ok['H2'] else 'FAIL'}")
    ref, zs = dj.a2_ref("diabetes", 11, 3, 3)
    keys, _ = al.list_mixture(zs[int(ref["lbuild_pick"])], 3, p)
    ro_h, root, U, nt = readout(lp, codes_of(np.array(list(keys.values()))), p)
    nbm = [m for m in ro_h if any(lp[m ^ (1 << j)] > lp[m] for j in range(p))]
    ok["H3"] = not nbm
    print(f"H3 every reported mode is a local mode of the exact posterior ({len(ro_h)} modes from A2 K 3's list, "
          f"{len(U)} sets, {nt} touched) -> {'pass' if ok['H3'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--analyze")
    ap.add_argument("--krule", help="sec. 50.116: the K rule on a CSV with the full readouts")
    a = ap.parse_args()
    if a.krule:
        krule(a.krule); return
    if a.check:
        checks(); return
    if a.analyze:
        analyze(a.analyze); return
    from multiprocessing import Pool
    jobs = dj.JOBS if not a.only else [(d, int(s), int(g)) for d, s, g in (x.split(":") for x in a.only)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = []
    with Pool(a.procs) as pool:
        for rs in pool.imap_unordered(run_one, jobs):                    # written after every problem
            rows += rs
            with open(a.out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
