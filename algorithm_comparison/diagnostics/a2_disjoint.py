"""Plan sec. 50.112: A2 with disjoint components (user, 2026-12-21: "The set disjoint sounds good ... prepare an option
to fit the disjoint").

Family     q(gamma) = sum_k pi_k q_k(gamma). Component k is a leaf of a binary tree over feature sets: a few defining
           features fixed (gamma_D = c, the leaf's event, e.g. "+5 -6") and a product of Bernoullis on the other (free)
           features. The leaves are pairwise disjoint and together hold every set. Nested in A2's family (inclusion
           probabilities 0 or 1 on the defining features).
Objective  the same KL(q || p(gamma | y)). With disjoint supports it splits exactly:
             G_k = E_{q_k}[log q_k - score]     (score = log p(y | set) + log p(set), unnormalised)
             pi_k = softmax(-G_k)               (the weights are not free parameters)
             KL = log Z - log sum_k exp(-G_k)
           so a leaf is fitted alone (a one-component listed fit on its free features, a2_listed.fit_L) and adding a
           leaf never refits the others. If every leaf fits its part of the posterior exactly, pi_k = P(event k | y).
Build      root: l_build's first component (search over the score, sharpness grid, fit_L with K 1).
           Step: the search of l_build for the set g whose added weight would lower the KL most (gain on the current
           mixture); the leaf holding g is split on a free feature j where g differs from the leaf's most probable set
           (at most MAX_CAND, smallest |logit| first). The child holding g starts on g (sharpness grid), the other
           child from the leaf's logits; both are fitted. The split with the lowest KL is kept. K leaves = K - 1 splits.
Listing    as a2_listed (each leaf's sets until 1 - 1e-3 of its mass, cap 5000, all single flips), on its free features;
           log Z^ = log-sum over every set scored so far (shared by the leaves).
Usage      a2_disjoint.py --check
           a2_disjoint.py --dataset diabetes --seeds 11 12 --K 3 --group-size 3 --out x.csv   (Mai et al.'s model)
"""
import argparse, csv, json, os, sys, time
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2_exact as ax                                       # noqa: E402
import a2_listed as al                                      # noqa: E402
import a2_factorial as af                                   # noqa: E402

TARGET, CAP = al.TARGET, al.CAP
MAX_CAND = 8
COMBO = ("int", "noise", "int")


# ------------------------------------------------------------------------------------------------ leaves
class Sub:
    """The target seen from a leaf: sets over its free features, embedded with the leaf's fixed values; log Z^ is the
    global one (every set scored so far), so a leaf's listed objective is G_k + log Z^."""
    def __init__(self, T, fix_idx, fix_val):
        self.T = T; self.fi = np.asarray(fix_idx, int); self.fv = np.asarray(fix_val, np.uint8)
        self.free = np.setdiff1d(np.arange(T.p), self.fi); self.p = len(self.free)

    def full(self, g):
        h = np.zeros(self.T.p, np.uint8); h[self.fi] = self.fv; h[self.free] = np.asarray(g, np.uint8)
        return h

    def score(self, g):
        return self.T.score(self.full(g))

    def logZ(self):
        return self.T.logZ()


def leaf(T, fix, th, start=None):
    """Fit a leaf with fixed values fix (dict feature -> 0/1) from logits th on its free features (start: an already
    fitted (z, record) to reuse). Returns dict(fix, free, th, G, keys, lm, info)."""
    S = Sub(T, sorted(fix), [fix[j] for j in sorted(fix)])
    if S.p == 0:                                                         # the leaf is one set
        return dict(fix=dict(fix), free=S.free, th=np.zeros(0), G=-T.score(S.full([])), keys=None, lm=0.0, S=S,
                    info=dict(rounds=0, n_list=1, cov=1.0, left=0.0, grew=False))
    F, z, info = al.fit_L(np.concatenate([np.asarray(th, float), [0.0]]), 1, S, TARGET, CAP)
    keys = al.fit_L.keys; th = z[:S.p]
    M = np.array(list(keys.values()), float)
    lm = float(logsumexp(M @ (-np.logaddexp(0, -th)) + (1 - M) @ (-np.logaddexp(0, th))))
    return dict(fix=dict(fix), free=S.free, th=th, G=F - info["lz"], keys=keys, lm=lm, S=S, info=info)


def kl_tree(leaves, lz):
    G = np.array([l["G"] for l in leaves])
    return float(lz - logsumexp(-G)), np.exp(-G - logsumexp(-G))


def mode(l, p):
    g = np.zeros(p, int)
    for j, v in l["fix"].items():
        g[j] = v
    g[l["free"]] = (l["th"] > 0).astype(int)
    return g


def find(leaves, g):
    for i, l in enumerate(leaves):
        if all(g[j] == v for j, v in l["fix"].items()):
            return i
    raise ValueError("leaves do not cover the set")


def lq_fun(leaves):
    """log q~(set) of the tree (each leaf restricted to its list and renormalised there; -700 off the lists)."""
    G = np.array([l["G"] for l in leaves]); lpi = -G - logsumexp(-G)
    def f(g):
        i = find(leaves, g); l = leaves[i]
        if l["keys"] is None:
            return float(lpi[i])
        gf = np.asarray(g, np.uint8)[l["free"]]
        if al.key(gf) not in l["keys"]:
            return -700.0
        th = l["th"]
        return float(lpi[i] + gf @ (-np.logaddexp(0, -th)) + (1 - gf) @ (-np.logaddexp(0, th)) - l["lm"])
    return f


def start_logits(S, g, T):
    """Sharpness of a leaf started on set g (its free part): the lowest start KL among the listable values (a2_listed
    first_start), the sharpest if none is listable."""
    gf = np.asarray(g)[S.free]; lz = T.logZ()
    def kl_of(c, force=False):
        m, _, complete = al.list_component(al.logit_start(gf, c), TARGET, CAP)
        if not complete and not force:
            return None
        lp = np.array([S.score(r) for r in m]) - lz
        lq = al.lq_trunc(np.concatenate([al.logit_start(gf, c), [0.0]]), m.astype(float), 1)
        return float(np.exp(lq) @ (lq - lp))
    fs = al.first_start(gf, kl_of) or (al.SHARP[-1], kl_of(al.SHARP[-1], force=True))
    return al.logit_start(gf, fs[0]), fs[0]


# ------------------------------------------------------------------------------------------------ build-up
def d_build(z0, K, T, A, rng, n_steps=2000, start_size=None, max_cand=MAX_CAND):
    p = T.p; th0 = z0[:K * p].reshape(K, p)
    sc = al.mh_search_f(T.score, p, al.start_set(th0[0], start_size), A, rng, n_steps)
    g, _ = max(sc.values(), key=lambda x: x[1])
    t, c = start_logits(Sub(T, [], []), g, T)
    leaves = [leaf(T, {}, t)]
    F, _ = kl_tree(leaves, T.logZ())
    rec = [dict(F=F, set="-".join(map(str, np.flatnonzero(g))), sharp=c, scored_first=len(sc), n_list=leaves[0]["info"]["n_list"])]
    for k in range(1, K):
        lz = T.logZ(); F, _ = kl_tree(leaves, lz); lqf = lq_fun(leaves)
        def lg(h):
            gn, _ = al.gain_F(lqf(h), T.score(h) - lz, F)
            return float(np.log(max(float(gn), 1e-300)))
        sc = al.mh_search_f(lg, p, al.start_set(th0[k], start_size), A, rng, n_steps)
        g, v = max(sc.values(), key=lambda x: x[1])
        i = find(leaves, g); l = leaves[i]; md = mode(l, p)
        free = list(l["free"]); thl = dict(zip(free, l["th"]))
        cand = [j for j in free if g[j] != md[j]]
        if not cand or max_cand is None:                                 # g is the leaf's own mode, or every free feature asked
            cand = free
        cand = sorted(cand, key=lambda j: abs(thl[j]))[:max_cand]
        best = None
        for j in cand:
            fa = dict(l["fix"]); fa[j] = int(g[j]); fb = dict(l["fix"]); fb[j] = 1 - int(g[j])
            Sa = Sub(T, sorted(fa), [fa[q] for q in sorted(fa)])
            ta = start_logits(Sa, g, T)[0] if Sa.p else np.zeros(0)
            la = leaf(T, fa, ta)
            lb = leaf(T, fb, np.array([thl[q] for q in free if q != j]))
            new = leaves[:i] + [la, lb] + leaves[i + 1:]
            Fn, _ = kl_tree(new, T.logZ())
            if best is None or Fn < best[0]:
                best = (Fn, j, new)
        Fn, j, leaves = best
        rec.append(dict(F=Fn, gain=float(np.exp(v)), set="-".join(map(str, np.flatnonzero(g))), split_leaf=i, split=j,
                        n_cand=len(cand), scored=len(sc), n_list=max(q["info"]["n_list"] for q in leaves),
                        left=max(q["info"]["left"] for q in leaves)))
    return leaves, rec


# ------------------------------------------------------------------------------------------------ readout
def as_mixture(leaves, p):
    """Inclusion probabilities (K, p) with the defining features at exactly 0 / 1, and log weights."""
    G = np.array([l["G"] for l in leaves]); lw = -G - logsumexp(-G)
    alpha = np.zeros((len(leaves), p))
    for k, l in enumerate(leaves):
        for j, v in l["fix"].items():
            alpha[k, j] = v
        alpha[k, l["free"]] = 1 / (1 + np.exp(-l["th"]))
    return alpha, lw


def exact_lq(leaves, M):
    """log q(gamma) of the tree on every enumerated set (untruncated leaves)."""
    alpha, lw = as_mixture(leaves, M.shape[1])
    a = np.clip(alpha, 1e-300, 1); b = np.clip(1 - alpha, 1e-300, 1)
    return logsumexp(M @ np.log(a).T + (1 - M) @ np.log(b).T + lw, axis=1)


def event(l):
    return " ".join(f"{'+' if v else '-'}{j}" for j, v in sorted(l["fix"].items())) or "all"


def readout(leaves, p, ex=None):
    alpha, lw = as_mixture(leaves, p)
    out = []
    for k, l in sorted(enumerate(leaves), key=lambda x: -lw[x[0]]):
        d = dict(event=event(l), w=float(np.exp(lw[k])), set="-".join(map(str, np.flatnonzero(alpha[k] >= 0.5))),
                 free=int(((alpha[k] > 0.1) & (alpha[k] < 0.9)).sum()))
        if ex is not None:
            inside = np.all(ex["masks"][:, list(l["fix"])] == [l["fix"][j] for j in l["fix"]], axis=1) if l["fix"] else \
                np.ones(len(ex["masks"]), bool)
            d["Z"] = float(np.exp(ex["logprob"][inside]).sum())
        out.append(d)
    return out


# ------------------------------------------------------------------------------------------------ runs
def prep(dataset, seed, gsize):
    """Design, Mai et al.'s model and its enumeration of one problem."""
    pub = dataset in ax.PUBLIC
    Xs, y, sigma, G, cols, rmax = ax.design(dataset, 0 if pub else seed, 1 if pub else gsize)
    p = Xs.shape[1]; planted = [] if pub else [g[0] for g in G]
    model = af.Model(Xs, y, sigma, *COMBO, 5)
    masks, ll, v = af.enumerate_lik(model); ex = af.exact(masks, ll, v, p, COMBO[2], 5)
    return dict(Xs=Xs, G=G, p=p, planted=planted, model=model, ex=ex)


def run_disjoint(dataset, seed, K, gsize=3, n_each=5, n_steps=2000, start_size=5, prob=None, max_cand=MAX_CAND):
    """The disjoint build-up from the five random vectors of sec. 50.81 (as a2_listed.run_listed), Mai et al.'s model;
    exact KL of every start, the start chosen by the listed KL. prob: prep()'s output, to enumerate a problem once."""
    prob = prob or prep(dataset, seed, gsize)
    Xs, G, p, planted, model, ex = (prob[k] for k in ("Xs", "G", "p", "planted", "model", "ex"))
    M = ex["masks"].astype(float); lp = ex["logprob"]
    rng = np.random.default_rng((50081, seed, len(dataset), gsize))
    rand = [np.concatenate([rng.normal(0, 2, K * p), np.zeros(K)]) for _ in range(n_each)]
    A = np.abs(np.nan_to_num(np.corrcoef(Xs, rowvar=False))); np.fill_diagonal(A, 0.0)
    srng = lambda i: np.random.default_rng((50101, seed, len(dataset), gsize, K, i))
    T = af.FTarget(model)
    res = []; t0 = time.perf_counter()
    for i in range(n_each):
        t1 = time.perf_counter()
        leaves, rec = d_build(rand[i], K, T, A, srng(i), n_steps, start_size, max_cand)
        lq = exact_lq(leaves, M)
        res.append(dict(start=i, leaves=leaves, rec=rec, kl=float(np.exp(lq) @ (lq - lp)), sec=round(time.perf_counter() - t1, 2)))
    lz = T.logZ()
    for r in res:
        r["F_listed"] = kl_tree(r["leaves"], lz)[0]
        r["read"] = readout(r["leaves"], p, ex)
    pick = min(range(n_each), key=lambda j: res[j]["F_listed"])
    alpha, lw = as_mixture(res[pick]["leaves"], p)
    sr = ax.support_readout(alpha, lw, G, ex)
    row = dict(dataset=dataset, seed=seed, K=K, p=p, gsize=gsize, combo=af.name(COMBO), logZ=ex["logZ"],
               d_kl=res[pick]["kl"], d_kl_starts=";".join(f"{r['kl']:.4f}" for r in res), d_pick=pick,
               d_F_listed=res[pick]["F_listed"], d_logZ_gap=ex["logZ"] - lz, d_n_scored=len(T.cache),
               d_left_max=max(s.get("left", 0.0) for r in res for s in r["rec"]),
               d_events=";".join(f"{q['w']:.3f}|{q['Z']:.3f}:{q['event']}:{q['set']}" for q in res[pick]["read"]),
               d_sec=round(time.perf_counter() - t0, 1), **{f"d_{k}": v for k, v in sr.items()})
    if planted:
        row["d_found"], row["d_union"] = af.found(row["d_comps"], planted)
    else:
        row["d_union"] = af.found(row["d_comps"], [])[1]
    trace = [dict(start=r["start"], kl=r["kl"], F_listed=r["F_listed"], sec=r["sec"], steps=r["rec"], read=r["read"])
             for r in res]
    return row, trace


# ------------------------------------------------------------------------------------------------ comparison (sec. 50.112)
RES = os.environ.get("AMVI_RESULTS", os.path.join(os.path.dirname(HERE), "results", "amvi"))   # stored A2 fits
LIVE = 0.01
JOBS = [(d, s, g) for g in (4, 3) for d in ("diabetes", "preterm") for s in range(11, 21)]
JOBS = JOBS[:20] + [("hitters", 0, 1), ("college", 0, 1)] + JOBS[20:] + [("uscrime", 0, 1)]   # the largest enumerations first


def a2_ref(dataset, seed, gsize, K):
    """A2's stored fit (sec. 50.110 planted, sec. 50.104 public): the CSV row and the z of every start."""
    if dataset in ax.PUBLIC:
        stem = os.path.join(RES, "a2_factorial", f"A2X_pub_K{K}_{dataset}")
        if not os.path.exists(stem + ".csv"):
            stem += "_int"
    else:
        stem = os.path.join(RES, "a2_startcheck", f"A2S_g{gsize}_K{K}_{dataset}")
    rows = [r for r in csv.DictReader(open(stem + ".csv")) if r["combo"] == af.name(COMBO)
            and (dataset in ax.PUBLIC or int(r["seed"]) == seed)]
    r = rows[0]
    res = json.load(open(stem + ".json"))[r["seed"]][af.name(COMBO)]["lbuild"]
    return r, [np.asarray(q["z"], float) for q in res]


def a2_live(z, K, p):
    """A2 fit -> [(weight, modal set, free features)] of its live components (identical ones merged)."""
    th = z[:K * p].reshape(K, p); ph = z[K * p:]
    alpha = 1 / (1 + np.exp(-th)); lw = ph - logsumexp(ph)
    keep, wt = ax.merge_identical(lw, [alpha])
    out = [(float(w), frozenset(np.flatnonzero(alpha[k] >= 0.5).tolist()), int(((alpha[k] > 0.1) & (alpha[k] < 0.9)).sum()))
           for k, w in zip(keep, wt) if w >= LIVE]
    return sorted(out, key=lambda x: -x[0])


def d_live(read):
    """Disjoint start's readout -> [(weight, modal set, free features, event, exact probability of the event)]."""
    return [(q["w"], frozenset(map(int, q["set"].split("-"))) if q["set"] else frozenset(), q["free"], q["event"], q["Z"])
            for q in read if q["w"] >= LIVE]


def agreement(per_start):
    """Share of the pairs of starts whose readouts (a frozenset each) coincide."""
    n = len(per_start); pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return sum(per_start[i] == per_start[j] for i, j in pairs) / len(pairs)


def compare_one(job, max_cand=MAX_CAND):
    dataset, seed, gsize = job
    t0 = time.perf_counter(); prob = prep(dataset, seed, gsize); t_ex = time.perf_counter() - t0
    p = prob["p"]; out = []
    for K in (2, 3, 4):
        r, tr = run_disjoint(dataset, seed, K, gsize, prob=prob, max_cand=max_cand)
        ref, zs = a2_ref(dataset, seed, gsize, K)
        a_pick = a2_live(zs[int(ref["lbuild_pick"])], K, p)
        d_pick = d_live(tr[r["d_pick"]]["read"])
        gaps = [abs(w - Z) for w, _, _, _, Z in d_pick]
        row = dict(family="public" if dataset in ax.PUBLIC else f"planted{p}", dataset=dataset, seed=seed, K=K, p=p,
                   d_kl=r["d_kl"], a_kl=float(ref["lbuild_kl"]), diff=r["d_kl"] - float(ref["lbuild_kl"]),
                   d_kl_starts=r["d_kl_starts"], a_kl_starts=ref["lbuild_kl_starts"],
                   d_found=r.get("d_found", np.nan), a_found=float(ref["lbuild_found"]) if ref.get("lbuild_found") not in (None, "") else np.nan,
                   d_union=r["d_union"], a_union=float(ref["lbuild_union"]),
                   d_live=len(d_pick), a_live=len(a_pick),
                   d_agree_sets=agreement([frozenset(x[1] for x in d_live(s["read"])) for s in tr]),
                   a_agree_sets=agreement([frozenset(x[1] for x in a2_live(z, K, p)) for z in zs]),
                   d_agree_events=agreement([frozenset(x[3] for x in d_live(s["read"])) for s in tr]),
                   d_free_mean=float(np.mean([x[2] for x in d_pick])), a_free_mean=float(np.mean([x[2] for x in a_pick])),
                   d_gap_max=max(gaps), d_gap_n02=sum(g <= 0.02 for g in gaps), d_gap_n=len(gaps),
                   d_sec=r["d_sec"], a_sec=float(ref["lbuild_sec"]), exact_sec=round(t_ex, 1),
                   d_events=r["d_events"], a_comps=";".join(f"{w:.3f}:{'-'.join(map(str, sorted(s)))}" for w, s, _ in a_pick),
                   max_cand=max_cand)
        out.append(row)
        print(f"{dataset} {seed} p {p} K {K}: disjoint {row['d_kl']:.4f} A2 {row['a_kl']:.4f} diff {row['diff']:+.4f} | "
              f"found {row['d_found']} / {row['a_found']} | agree {row['d_agree_sets']:.1f} / {row['a_agree_sets']:.1f} | "
              f"{row['d_sec']:.0f}s", flush=True)
    return out


def analyze(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    fl = lambda xs: float(np.mean(xs)) if xs else float("nan")
    verdict = {}
    for fam in ("planted15", "planted20"):
        R = [r for r in rows if r["family"] == fam]
        if not R:
            continue
        within = sum(r["diff"] <= 0.02 for r in R); better = sum(r["diff"] < -0.02 for r in R)
        dfound, afound = fl([r["d_found"] for r in R]), fl([r["a_found"] for r in R])
        ok = within >= 54 and dfound >= afound - 0.1 and len(R) == 60
        verdict[fam] = "PASS" if ok else "FAIL"
        byK = {int(K): sum(r["diff"] <= 0.02 for r in R if r["K"] == K) for K in (2, 3, 4)}
        print(f"==== {fam}: {len(R)} fits; within 0.02 of A2 in {within} (K {byK}); disjoint better by > 0.02 in {better}; "
              f"mean diff {fl([r['diff'] for r in R]):+.4f}, max {max(r['diff'] for r in R):+.4f}")
        print(f"  found disjoint {dfound:.3f} A2 {afound:.3f}; union {fl([r['d_union'] for r in R]):.2f} / {fl([r['a_union'] for r in R]):.2f}"
              f" -> {verdict[fam]}")
        for K in (2, 3, 4):
            S = [r for r in R if r["K"] == K]
            print(f"  K {K}: start agreement (modal sets) disjoint {fl([r['d_agree_sets'] for r in S]):.2f} A2 "
                  f"{fl([r['a_agree_sets'] for r in S]):.2f}; events {fl([r['d_agree_events'] for r in S]):.2f} | live "
                  f"{fl([r['d_live'] for r in S]):.2f} / {fl([r['a_live'] for r in S]):.2f} | free features {fl([r['d_free_mean'] for r in S]):.1f}"
                  f" / {fl([r['a_free_mean'] for r in S]):.1f} | weight within 0.02 of event prob. {int(sum(r['d_gap_n02'] for r in S))}"
                  f" of {int(sum(r['d_gap_n'] for r in S))} leaves, max gap {max(r['d_gap_max'] for r in S):.3f} | sec median "
                  f"{np.median([r['d_sec'] for r in S]):.1f} / {np.median([r['a_sec'] for r in S]):.1f}")
        for r in sorted(R, key=lambda r: -r["diff"]):
            if r["diff"] > 0.02:
                print(f"    loss {r['dataset']} {int(r['seed'])} K {int(r['K'])}: {r['d_kl']:.4f} vs {r['a_kl']:.4f} ({r['diff']:+.4f}); "
                      f"events {r['d_events']} | A2 {r['a_comps']}")
    print("==== public (A2 fits of sec. 50.104, old search start)")
    for r in sorted([r for r in rows if r["family"] == "public"], key=lambda r: (r["dataset"], r["K"])):
        print(f"  {r['dataset']} K {int(r['K'])}: disjoint {r['d_kl']:.4f} A2 {r['a_kl']:.4f} ({r['diff']:+.4f}); union "
              f"{int(r['d_union'])} / {int(r['a_union'])}; agreement {r['d_agree_sets']:.1f} / {r['a_agree_sets']:.1f}; free "
              f"{r['d_free_mean']:.1f} / {r['a_free_mean']:.1f}; gap max {r['d_gap_max']:.3f}\n      events {r['d_events']}\n"
              f"      A2 {r['a_comps']}")
    print("VERDICT", verdict)


# ------------------------------------------------------------------------------------------------ checks
def checks():
    """D1 every set listed: the tree's listed KL (log Z - log sum exp(-G)) = the exact KL of the same mixture over the
         enumeration, and its weights = softmax(-G).
    D2 the tree as an A2 mixture (defining features at logits +-25) gives the same KL by ax.a2_obj (within 1e-6).
    D3 along a build-up the exact KL never rises.
    D4 with every set listed: pi_k = Z_k exp(-KL(q_k || p_k)) / sum_l (...), Z_k and KL_k computed directly."""
    global TARGET, CAP
    ok = {}
    Xs, y, sigma, G, cols, rmax = ax.design("diabetes", 11, 3)
    p = Xs.shape[1]; model = af.Model(Xs, y, sigma, *COMBO, 5)
    masks, ll, v = af.enumerate_lik(model); ex = af.exact(masks, ll, v, p, COMBO[2], 5)
    M = ex["masks"].astype(float); lp = ex["logprob"]
    A = np.abs(np.nan_to_num(np.corrcoef(Xs, rowvar=False))); np.fill_diagonal(A, 0.0)
    TARGET, CAP = 2.0, 2 ** p + 1                                     # every set listed
    T = af.FTarget(model)
    for g in ex["masks"]:
        T.score(g)
    z0 = np.concatenate([np.random.default_rng(5).normal(0, 2, 4 * p), np.zeros(4)])
    leaves, rec = d_build(z0, 4, T, A, np.random.default_rng(2), 2000, 5)
    lz = T.logZ(); Fl, pi = kl_tree(leaves, lz)
    lq = exact_lq(leaves, M); Fe = float(np.exp(lq) @ (lq - lp))
    alpha, lw = as_mixture(leaves, p)
    ok["D1"] = abs(lz - ex["logZ"]) < 1e-9 and abs(Fl - Fe) < 1e-8 and np.allclose(np.exp(lw), pi)
    print(f"D1 listed KL {Fl:.10f} vs exact KL of the same mixture {Fe:.10f}; log Z^ - log Z {lz - ex['logZ']:.1e} "
          f"-> {'pass' if ok['D1'] else 'FAIL'}")
    th = np.log(np.clip(alpha, 1e-11, 1 - 1e-11)) - np.log(np.clip(1 - alpha, 1e-11, 1 - 1e-11))
    Fa, _ = ax.a2_obj(np.concatenate([np.clip(th, -25, 25).ravel(), lw]), M, lp, len(leaves))
    ok["D2"] = abs(Fa - Fe) < 1e-6
    print(f"D2 as an A2 mixture: a2_obj {Fa:.10f} vs {Fe:.10f} -> {'pass' if ok['D2'] else 'FAIL'}")
    seq = [r["F"] for r in rec]
    ok["D3"] = all(b <= a + 1e-9 for a, b in zip(seq, seq[1:]))
    print(f"D3 KL along the build-up {' > '.join(f'{x:.4f}' for x in seq)} -> {'pass' if ok['D3'] else 'FAIL'}")
    bad = 0.0; pex = np.exp(lp); terms = []
    for l in leaves:
        inside = np.all(ex["masks"][:, list(l["fix"])] == [l["fix"][j] for j in l["fix"]], axis=1) if l["fix"] else np.ones(len(M), bool)
        Z = pex[inside].sum(); pk = pex[inside] / Z
        th = l["th"]; Mi = M[inside][:, l["free"]]
        lqk = Mi @ (-np.logaddexp(0, -th)) + (1 - Mi) @ (-np.logaddexp(0, th))
        terms.append(np.log(Z) - float(np.exp(lqk) @ (lqk - np.log(pk))))
    pred = np.exp(np.array(terms) - logsumexp(terms))
    bad = float(np.max(np.abs(pred - pi)))
    ok["D4"] = bad < 1e-8
    print(f"D4 weights = Z_k exp(-KL_k) normalised: max |diff| {bad:.1e}; events "
          + "; ".join(f"{q['event']} w {q['w']:.3f} Z {q['Z']:.3f}" for q in readout(leaves, p, ex))
          + f" -> {'pass' if ok['D4'] else 'FAIL'}")
    TARGET, CAP = al.TARGET, al.CAP
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dataset", choices=["diabetes", "preterm", *ax.PUBLIC])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(11, 21)))
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--group-size", dest="gsize", type=int, default=3)
    ap.add_argument("--n-each", dest="n_each", type=int, default=5)
    ap.add_argument("--out")
    ap.add_argument("--compare", action="store_true", help="sec. 50.112: 40 planted + 3 public problems, K 2-4, vs A2")
    ap.add_argument("--only", nargs="+", help="with --compare: only these dataset:seed:gsize jobs")
    ap.add_argument("--all-cand", dest="all_cand", action="store_true", help="every free feature of the leaf a split candidate (no cap)")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--analyze")
    a = ap.parse_args()
    if a.check:
        checks(); return
    if a.analyze:
        analyze(a.analyze); return
    if a.compare:
        from functools import partial
        from multiprocessing import Pool
        jobs = JOBS if not a.only else [(d, int(s), int(g)) for d, s, g in (x.split(":") for x in a.only)]
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        rows_ = []
        with Pool(a.procs) as pool:
            for rs in pool.imap_unordered(partial(compare_one, max_cand=None if a.all_cand else MAX_CAND), jobs):
                rows_ += rs                                              # written after every problem
                with open(a.out, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows_[0].keys())); w.writeheader(); w.writerows(rows_)
        return
    rows_, trajs = [], {}
    seeds = [0] if a.dataset in ax.PUBLIC else a.seeds
    for s in seeds:
        r, tr = run_disjoint(a.dataset, s, a.K, a.gsize, n_each=a.n_each)
        rows_.append(r); trajs[str(s)] = tr
        print(f"{a.dataset} seed {s} K {a.K} p {r['p']}: disjoint KL {r['d_kl']:.4f} (starts {r['d_kl_starts']}) "
              f"{r['d_sec']:.0f}s | {r['d_events']}", flush=True)
        if a.out:
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_[0].keys())); w.writeheader(); w.writerows(rows_)
            with open(a.out[:-4] + ".json", "w") as f:
                json.dump(trajs, f, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
