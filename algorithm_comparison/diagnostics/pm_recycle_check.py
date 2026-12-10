"""Plan sec. 50.72 checks for GEMSS-pm recycling and end-drop (explicit_mix fit(recycle=...), end_drop).

R1  recycle=None reproduces the previous code (explicit_mix at --head) bit for bit: Gaussian fixed sigma, Gaussian
    learned noise, logistic (alpha, mu, v, weights after a coupled fit).
R2  the tilt enters both engines identically: one uncoupled sweep with a tilt, numba vs Python path, max |diff| < 1e-10;
    and it moves the tilted coordinate's mean in the tilt's direction.
R3  drop_deltas (common draws) agrees with the explicit difference of two objectives (the mixture with component k
    removed by remove_component vs the full one; independent draws, 16 batches each) within 4 combined s.e. for every
    k; a component forced to weight 1e-8 has |delta| < 1e-4.
R4  proposals keep the bookkeeping: weights sum to 1; split: the pair's mean average equals mu_k* and the dead slot
    carries k*'s weight; resid: the dead slot has weight 0.1 and the others keep their ratios.
R5  objective_crn is deterministic in its seed (same seed, same value).
Usage: pm_recycle_check.py --head <path to the previous explicit_mix.py>
"""
import argparse, copy, importlib.util, os, shutil, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "wrappers"))
sys.path.insert(0, HERE)
import explicit_mix as em                                  # noqa: E402
from pm_noise_check import toy                             # noqa: E402


def fitted(mod, X, y, K, seed, **kw):
    mm = mod.ExplicitMixture(X, y, K=K, tau=1.0, omega=None, seed=seed, **kw)
    mm.init_screened(sweeps=10); mm.meanfield_multistart(0, n_starts=4); mm.fit(n_iter=20, S=64)
    return mm


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--head", required=True); a = ap.parse_args()
    ok = {}
    # R1
    td = tempfile.mkdtemp()
    shutil.copy(a.head, os.path.join(td, "em_head.py"))
    spec = importlib.util.spec_from_file_location("em_head", os.path.join(td, "em_head.py"))
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    X, y, _, _ = toy(80, 120, 3)
    yb = (y > 0).astype(float)
    diffs = []
    for lab, yy, kw in (("gaussian", y, {}), ("learned noise", y, dict(learn_noise=True)),
                        ("logistic", yb, dict(lik="logistic"))):
        res = [fitted(mod, X, yy, 4, 5, **kw) for mod in (old, em)]
        d = max(float(np.max(np.abs(getattr(res[0], f) - getattr(res[1], f)))) for f in ("alpha", "mu", "v", "lw"))
        diffs.append(d); print(f"   R1 {lab}: max |diff| {d:.1e}")
    ok["R1"] = max(diffs) == 0.0
    print(f"R1 recycle=None vs previous code -> {'pass' if ok['R1'] else 'FAIL'}")
    # R2
    outs = []
    for eng in ("numba", "python"):
        mm = em.ExplicitMixture(X, y, K=2, tau=1.0, omega=None, seed=1, engine=eng)
        mm.alpha[1] = 0.1; mm.mu[1] = 0.0; mm.v[1] = 0.5
        tilt = np.zeros(mm.p); tilt[7] = 3.0
        mu_before = mm.mu[1, 7]
        mm.update_component(1, 0, 1.0, coupled=False, tilt=tilt)
        outs.append((mm.alpha[1].copy(), mm.mu[1].copy(), mm.v[1].copy()))
        mm2 = em.ExplicitMixture(X, y, K=2, tau=1.0, omega=None, seed=1, engine=eng)
        mm2.alpha[1] = 0.1; mm2.mu[1] = 0.0; mm2.v[1] = 0.5
        mm2.update_component(1, 0, 1.0, coupled=False)
        moved = mm.mu[1, 7] - mm2.mu[1, 7]
    d = max(float(np.max(np.abs(u - w))) for u, w in zip(*outs))
    ok["R2"] = d < 1e-10 and moved > 0
    print(f"R2 tilt: numba vs python max |diff| {d:.1e}; tilted mean shift {moved:+.3f} (> 0) -> "
          f"{'pass' if ok['R2'] else 'FAIL'}")
    # R3
    X3, y3, _, _ = toy(60, 25, 7)
    m3 = em.ExplicitMixture(X3, y3, K=4, tau=1.0, omega=None, seed=2, learn_noise=True)
    m3.init_screened(sweeps=10); m3.meanfield_multistart(0, n_starts=4); m3.fit(n_iter=60, S=128)
    lw = m3.lw.copy(); lw[3] = np.log(1e-8); m3.lw = lw - em._lse(lw, 0)
    md, se = m3.drop_deltas(M=4, N=16384, seed=11)
    good = []
    full = [m3.objective_crn(100 + i, 16384) for i in range(16)]
    for k in range(m3.K):
        mr = copy.deepcopy(m3); mr.remove_component(k)
        red = [mr.objective_crn(200 + i, 16384) for i in range(16)]
        dx = float(np.mean(red) - np.mean(full))
        sx = float(np.sqrt(np.var(red, ddof=1) / 16 + np.var(full, ddof=1) / 16))
        g = abs(md[k] - dx) <= 4 * np.sqrt(se[k] ** 2 + sx ** 2)
        good.append(g)
        print(f"   R3 k {k} (w {np.exp(m3.lw[k]):.2e}): common draws {md[k]:+.5f} +/- {se[k]:.5f}; explicit {dx:+.5f} +/- "
              f"{sx:.5f} -> {'ok' if g else 'MISMATCH'}")
    ok["R3"] = all(good) and abs(md[3]) < 1e-4
    print(f"R3 drop deltas -> {'pass' if ok['R3'] else 'FAIL'} (forced-dead |delta| {abs(md[3]):.1e})")
    # R4
    m4 = copy.deepcopy(m3)
    w0 = np.exp(m4.lw); d = 3
    oth = np.flatnonzero(np.arange(m4.K) != d); ks = int(oth[np.argmax(w0[oth])])
    mu_ks = m4.mu[ks].copy()
    m4._propose(d, "large"); w1 = np.exp(m4.lw)
    wo = w0.copy(); wo[d] = 0; wo /= wo.sum()
    c1 = (abs(w1.sum() - 1) < 1e-12 and np.allclose(0.5 * (m4.mu[ks] + m4.mu[d]), mu_ks)
          and abs(w1[d] - w1[ks]) < 1e-12 and abs(w1[d] - wo[ks] / 2) < 1e-9)
    m5 = copy.deepcopy(m3); m5._propose(d, "resid"); w2 = np.exp(m5.lw)
    keep = np.flatnonzero(np.arange(m5.K) != d)
    c2 = (abs(w2.sum() - 1) < 1e-12 and abs(w2[d] - 0.1) < 1e-9
          and np.allclose(w2[keep] / w2[keep].sum(), wo[keep] / wo[keep].sum()))
    ok["R4"] = bool(c1 and c2)
    print(f"R4 proposals: split {c1}, resid {c2} (resid support {np.flatnonzero(m5.alpha[d] >= 0.5).tolist()}) -> "
          f"{'pass' if ok['R4'] else 'FAIL'}")
    # R5
    v1, v2 = m3.objective_crn(5, 4096), m3.objective_crn(5, 4096)
    ok["R5"] = v1 == v2
    print(f"R5 objective_crn deterministic: {v1:.6f} vs {v2:.6f} -> {'pass' if ok['R5'] else 'FAIL'}")
    print("SUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})


if __name__ == "__main__":
    main()
