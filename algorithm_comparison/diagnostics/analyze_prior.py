"""Plan sec. 50: the prior as a design choice — semi-synthetic screen (F3J, full-data fits, D in {S, 10}).

Usage: analyze_prior.py <prior dir> <dselect dir> <exact dir> [pilot|stage1|rq1|bench|diag|temper|baselines|map|confirm|latent|decide|units|ratio|factorial|...|jointens]
  jointens  sec. 50.38: joint vs independent fits under the adopted defaults (W_*.csv, WR_*.csv); readings in the
            function's docstring.
  pilot   Student-t pilot (T_*.csv; diabetes X, S 1/3/5, replicates 1-10) vs the sss estimator (sec. 46 S_* rows) and
          the exact sss (sec. 47 X32_* rows) on the same replicates; applies the reading fixed in sec. 50.
  stage1  stage 1a (P_*.csv, Student-t grid PT_*.csv) plus the two spike-0.1 sss variants from secs. 46-47.
  rq1     stage 1b (B_*.csv, prior_rq1.py): union-F1, planted recovery, planted found; paired by seed vs the shipped
          default.
  bench   stage 1c (C_*.csv): per design (generator, rank, task, p), the same metrics plus planted found at Jaccard
          >= 0.5 and the share of signal features per solution; paired by seed vs the shipped default.
  diag    sec. 50.8 (D_*.csv): prior x start x noise; the readings stable / preferred / search vs model failure.
Variant = prior / spike s.d. (/ df, scale for Student-t). Truth metrics as in d_select.py: sel_recall_proxy (proxy
recall of the selected solution), share_true_mean, n_sig_full (fully correct near-optimal solutions), nsol.
Paired differences against the shipped default (sss estimator, spike 0.1): mean, '*' = 95 % CI excludes 0, 'e' = CI
inside +-0.02.
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 400)
CELL = ["xdata", "S", "pve"]
T = ["sel_recall_proxy", "share_true_mean", "n_sig_full", "nsol"]
REF = "mc/0.1"


def short(x, band=0.02):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return "n/a"
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); m = x.mean()
    return f"{m:+.3f}{'e' if (m - h > -band and m + h < band) else ('*' if (m - h > 0 or m + h < 0) else ' ')}"


def load(d, g):
    fs = [f for f in glob.glob(os.path.join(d, g)) if os.path.getsize(f) > 0]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def label(r):
    sp = f"{r.var_spike:g}"
    if r.prior == "student":
        eb = r.get("t_eb") if hasattr(r, "get") else None
        if isinstance(eb, str) and eb != "none":
            return f"t/eb-{eb}/df{r.t_df:g}/start{r.t_scale:g}"
        return f"t/df{r.t_df:g}/sc{r.t_scale:g}"
    return f"{r.prior}/{sp}"


def assemble(pdir, mcdir, exdir, pattern):
    mc = load(mcdir, "S_*.csv"); mc = mc[(mc.kind == "full") & (mc.arm == "F3J")].assign(prior="mc", var_spike=0.1)
    ex = load(exdir, "X32_*_F3J.csv"); ex = ex[ex.kind == "full"].assign(var_spike=0.1)
    new = pd.concat([load(pdir, p) for p in pattern], ignore_index=True)
    d = pd.concat([mc, ex, new], ignore_index=True)
    d = d[(d.D == d.S) | (d.D == 10)].copy()
    d["Dlab"] = np.where(d.D == d.S, "D=S", "D=10")
    d["variant"] = d.apply(label, axis=1)
    return d


def table(d, Dlab, cells):
    x = d[d.Dlab == Dlab]
    print(f"\n== {Dlab}: mean over replicates per cell")
    print(x.groupby(CELL + ["variant"])[["sel_recall_proxy", "share_true_mean", "n_sig_full"]].mean()
          .unstack("variant").round(2).to_string())
    w = x.pivot_table(index=CELL + ["rep"], columns="variant", values=T)
    print(f"\n== {Dlab}: mean over cells (each cell weighted equally)")
    m = x.groupby(CELL + ["variant"])[T].mean().groupby("variant").mean()
    print(m.sort_values("sel_recall_proxy", ascending=False).round(3).to_string())
    print(f"\n== {Dlab}: paired difference vs {REF}, per cell (proxy recall | share true | n_sig_full)")
    out = {}
    for v in sorted(set(x.variant) - {REF}):
        for t, ab in [("sel_recall_proxy", "rec"), ("share_true_mean", "share"), ("n_sig_full", "nsig")]:
            if (t, v) in w and (t, REF) in w:
                out[f"{v} {ab}"] = (w[(t, v)] - w[(t, REF)]).groupby(CELL).apply(short)
    print(pd.DataFrame(out).T.to_string())
    return m


def pilot(pdir, mcdir, exdir):
    d = assemble(pdir, mcdir, exdir, ["T_*.csv"])
    reps = sorted(set(d[d.prior == "student"].rep))
    d = d[(d.xdata == "diabetes") & d.S.isin([1, 3, 5]) & d.rep.isin(reps)]
    print("rows per variant:", d.groupby("variant").size().to_dict(), "replicates", reps)
    mS = table(d, "D=S", None)
    table(d, "D=10", None)
    t = mS[mS.index.str.startswith("t/")]
    best = t.sel_recall_proxy.idxmax()
    rec_ok = t.loc[best, "sel_recall_proxy"] >= mS.loc[REF, "sel_recall_proxy"] - 0.02
    sh_ok = t.loc[best, "share_true_mean"] >= mS.loc[REF, "share_true_mean"] - 0.02
    print(f"\n== Reading (sec. 50): best Student-t variant at D = S: {best}")
    print(f"   proxy recall {t.loc[best, 'sel_recall_proxy']:.3f} vs {REF} {mS.loc[REF, 'sel_recall_proxy']:.3f}"
          f" -> {'ok' if rec_ok else 'FAIL'};  share true {t.loc[best, 'share_true_mean']:.3f} vs"
          f" {mS.loc[REF, 'share_true_mean']:.3f} -> {'ok' if sh_ok else 'FAIL'}")
    print("   PASS: Student-t joins stage 1" if (rec_ok and sh_ok) else "   DROP Student-t")


def stage1(pdir, mcdir, exdir):
    d = assemble(pdir, mcdir, exdir, ["P_*.csv", "PT_*.csv", "PE_*.csv"])
    print("rows per variant:", d.groupby("variant").size().to_dict())
    for Dlab in ["D=S", "D=10"]:
        table(d, Dlab, None)


def rq1(pdir, *_):
    d = load(pdir, "B_*.csv")
    d["variant"] = d.apply(label, axis=1)
    print("seeds per variant:", d.groupby("variant").size().to_dict())
    M = ["union_f1", "planted_recovery", "n_planted_found", "n_distinct_raw", "fit_seconds"]
    out = d.groupby("variant")[M].mean()
    w = d.pivot_table(index="seed", columns="variant", values=["union_f1", "planted_recovery", "n_planted_found"])
    for t, ab in [("union_f1", "dUF1"), ("planted_recovery", "dplanted"), ("n_planted_found", "dfound")]:
        out[ab] = {v: short(w[(t, v)] - w[(t, REF)]) for v in out.index if v != REF and (t, v) in w}
    print(out.sort_values("union_f1", ascending=False).round(3).to_string())


def bench(pdir, *_):
    d = load(pdir, "C_*.csv")
    d["variant"] = d.apply(label, axis=1)
    d["design"] = d.apply(lambda r: f"{r.generator}" + (f" r{r['rank']}" if r.generator == "latent" else "")
                          + (" cls" if r.task == "classification" else "") + (f" p{r.p}" if r.p != 200 else ""), axis=1)
    M = ["union_f1", "planted_recovery", "n_planted_found", "n_planted_found50", "share_signal", "fit_seconds"]
    for ds_, x in d.groupby("design"):
        out = x.groupby("variant")[M].mean()
        out["seeds"] = x.groupby("variant").size()
        w = x.pivot_table(index="seed", columns="variant", values=["union_f1", "planted_recovery", "n_planted_found50"])
        for t, ab in [("union_f1", "dUF1"), ("planted_recovery", "dplanted"), ("n_planted_found50", "dfound50")]:
            out[ab] = {v: short(w[(t, v)] - w[(t, REF)]) for v in out.index if v != REF and (t, v) in w and (t, REF) in w}
        print(f"\n== {ds_}")
        print(out.sort_values("planted_recovery", ascending=False).round(3).to_string())


def diag(pdir, *_):
    d = load(pdir, "D_*.csv")
    d["variant"] = d.apply(label, axis=1)
    M = ["planted_recovery_raw", "n_planted_found_raw", "planted_recovery", "n_planted_found", "union_f1",
         "noise_var_final", "oracle_var", "elbo_model"]
    print(d.groupby(["variant", "init", "noise"])[M].mean().round(3).to_string())
    print("\n== readings per prior and noise: kept from planted start (raw, >= 0.8, of 3); found from default start;"
          " objective(planted) - objective(default), paired")
    for (v, nz), x in d.groupby(["variant", "noise"]):
        w = x.pivot_table(index="seed", columns="init", values=["n_planted_found_raw", "elbo_model"])
        kept = w[("n_planted_found_raw", "planted")].mean() if ("n_planted_found_raw", "planted") in w else np.nan
        found = w[("n_planted_found_raw", "default")].mean() if ("n_planted_found_raw", "default") in w else np.nan
        dobj = (short(w[("elbo_model", "planted")] - w[("elbo_model", "default")], band=0.0)
                if v.startswith("t/") is False and ("elbo_model", "planted") in w and ("elbo_model", "default") in w
                else "n/a (EB-scale t)")
        stable = kept >= 2
        pref = dobj.endswith("*") and dobj.startswith("+")
        verdict = ("search failure" if stable and pref and found < 0.5 else
                   "model failure" if not stable or (not dobj.startswith("n/a") and not pref) else "stable; preference n/a")
        print(f"  {v:22s} {nz:6s} kept {kept:.2f}  found {found:.2f}  d_objective {dobj:>12s}  -> {verdict}")


def temper(pdir, *_):
    """Sec. 50.10: random start, distinct design; F_* (lasso, temper-lasso, temper-oracle) with the D_* default-start
    partners (unit, oracle = fixed at the oracle). Readings fixed in sec. 50.10 before the results."""
    f = load(pdir, "F_*.csv")
    dd = load(pdir, "D_*.csv")
    dd = dd[(dd.init == "default") & dd.noise.isin(["unit", "oracle"]) & (dd.prior != "mc")]
    d = pd.concat([dd, f], ignore_index=True)
    d["variant"] = d.apply(label, axis=1)
    M = ["n_planted_found_raw", "planted_recovery_raw", "n_planted_found", "union_f1", "noise_var_final", "elbo_model"]
    order = ["unit", "lasso", "temper-lasso", "oracle", "temper-oracle"]
    g = d.groupby(["variant", "noise"])[M].mean().round(3)
    print(g.reindex([(v, n) for v in sorted(set(d.variant)) for n in order if (v, n) in g.index]).to_string())
    print("\nlasso / oracle noise variance (per seed): median %.2f, range %.2f-%.2f"
          % tuple(np.percentile(f.lasso_var / f.oracle_var, [50, 0, 100])) if len(f) else "")
    C = [("endpoint", "lasso", "unit"), ("path", "temper-lasso", "lasso"), ("estimate", "temper-oracle", "temper-lasso"),
         ("path@oracle", "temper-oracle", "oracle"), ("vs GEMSS", "temper-lasso", "unit")]
    print("\n== paired differences (seeds), '*' = 95 % CI excludes 0, 'e' = inside +-0.02: found_raw | recovery_raw | union-F1")
    for v, x in d.groupby("variant"):
        w = x.pivot_table(index="seed", columns="noise", values=M)
        for name, a, b in C:
            if (M[0], a) in w and (M[0], b) in w:
                cells = [short(w[(m, a)] - w[(m, b)]) for m in ("n_planted_found_raw", "planted_recovery_raw", "union_f1")]
                print(f"  {v:22s} {name:12s} {a:>13s} - {b:13s} " + "  ".join(f"{c:>8s}" for c in cells))
    print("\n== reading (sec. 50.10): a practical arm (lasso or temper-lasso) fixes the search if it finds >= 1.0 of 3"
          " planted solutions (raw, Jaccard >= 0.8) from the random start on average, without losing union-F1 vs unit"
          " (paired CI lower bound > -0.05)")
    for v, x in d.groupby("variant"):
        w = x.pivot_table(index="seed", columns="noise", values=M)
        for a in ("lasso", "temper-lasso"):
            if ("n_planted_found_raw", a) not in w or ("union_f1", "unit") not in w:
                continue
            fnd = w[("n_planted_found_raw", a)].mean()
            du = (w[("union_f1", a)] - w[("union_f1", "unit")]).dropna()
            lo = du.mean() - stats.t.ppf(0.975, len(du) - 1) * du.std(ddof=1) / np.sqrt(len(du))
            ok = fnd >= 1.0 and lo > -0.05
            print(f"  {v:22s} {a:13s} found {fnd:.2f}  union-F1 vs unit {du.mean():+.3f} (lower {lo:+.3f})"
                  f" -> {'FIXES the search' if ok else 'no fix'}")


def baselines(pdir, *_):
    """Sec. 50.12: the paper's RQ1 methods on the distinct design (G_*.csv, tuned_compare.py). Per method the grid
    setting with the best seed-mean planted recovery (generous to every method), and the one with the best
    union-F1 (the paper's RQ1 choice). GEMSS's F3J priors from stage 1c (C_distinct_*) for reference.
    Readings fixed in sec. 50.12 before the results."""
    d = load(pdir, "G_*.csv")
    M = ["n_planted_found", "n_planted_found50", "planted_recovery", "sol_recovered_08", "union_f1", "dissim",
         "fit_seconds"]
    print("rows per method:", d.groupby("method").size().to_dict(), " seeds:", d.seed.nunique())
    g = complete_grid(d, M)
    missing = sorted(set(d.method) - set(g.index.get_level_values(0)))
    if missing:
        print("no valid results for:", missing)
    for crit in ["planted_recovery", "union_f1"]:
        best = g.loc[g.groupby(level=0)[crit].idxmax()].sort_values("planted_recovery", ascending=False)
        print(f"\n== best grid setting per method by seed-mean {crit}")
        print(best.round(3).to_string())
    c = load(pdir, "C_distinct_*.csv")
    if len(c):
        c["variant"] = c.apply(label, axis=1)
        print("\n== reference: GEMSS F3J priors, stage 1c (sec. 50.7), same data")
        print(c.groupby("variant")[["n_planted_found", "n_planted_found50", "planted_recovery", "union_f1"]]
              .mean().sort_values("planted_recovery", ascending=False).round(3).to_string())
    best = g.loc[g.groupby(level=0)["planted_recovery"].idxmax()]
    print("\n== reading (sec. 50.12): a method recovers the alternatives if it finds >= 1.0 of 3 planted solutions"
          " (Jaccard >= 0.8) on average at its best setting")
    for (meth, hp), r in best.iterrows():
        print(f"  {meth:11s} {hp:32s} found {r.n_planted_found:.2f}  -> "
              f"{'RECOVERS' if r.n_planted_found >= 1.0 else 'does not recover'}")


def complete_grid(x, M):
    """Seed-means per (method, hp), keeping only settings with valid planted recovery and union-F1 on every seed of x
    (sec. 50.15: BB-SSL l0 5 / l1 0.5 was OOM-killed on 22/25 seeds; its 3-seed mean must not win the selection, and
    the paired comparisons need all seeds). Excluded settings are printed."""
    ok = x.dropna(subset=["planted_recovery", "union_f1"]).groupby(["method", "hp"]).seed.nunique()
    full = ok[ok == x.seed.nunique()].index
    for k in x.groupby(["method", "hp"]).size().index.difference(full):
        print(f"  excluded (valid on {ok.get(k, 0)}/{x.seed.nunique()} seeds): {k[0]} {k[1]}")
    g = x.groupby(["method", "hp"])[M].mean()
    return g.loc[g.index.isin(full)]


def dmap(pdir, *_):
    """Sec. 50.14: the paper's methods across designs (G_* = distinct, H_* = stage-1c regression designs). Per design
    and method the grid setting with the best seed-mean planted recovery (as in sec. 50.12); paired differences
    against the published GEMSS (GEMSSjoint at its own best setting). GEMSS's best F3J prior from stage 1c for
    reference. Readings fixed in sec. 50.14 before the results."""
    d = pd.concat([load(pdir, "G_*.csv"), load(pdir, "H_*.csv")], ignore_index=True)
    d["design"] = np.where(d.structure == "distinct", "distinct",
                           np.where(d.structure == "equicorr", "equicorr",
                                    "latr" + d.latent_rank.astype(str) + np.where(d.p > 200, "p" + d.p.astype(str), "")))
    M = ["n_planted_found", "planted_recovery", "union_f1", "dissim"]
    cname = {"latr2p1000": "latr2p1000"}
    for dz, x in d.groupby("design"):
        print(f"\n==== {dz}: rows per method {x.groupby('method').size().to_dict()}")
        g = complete_grid(x, M)
        best = g.loc[g.groupby(level=0)["planted_recovery"].idxmax()]
        print(best.sort_values("planted_recovery", ascending=False).round(3).to_string())
        if "GEMSSjoint" not in best.index.get_level_values(0):
            continue
        ghp = best.loc["GEMSSjoint"].index[0]
        gj = x[(x.method == "GEMSSjoint") & (x.hp == ghp)].set_index("seed")
        print(f"  paired vs published GEMSS ({ghp}): method - GEMSS, '*' = 95 % CI excludes 0: recovery | union-F1")
        for (meth, hp), _ in best.iterrows():
            if meth == "GEMSSjoint":
                continue
            o = x[(x.method == meth) & (x.hp == hp)].set_index("seed")
            print(f"    {meth:6s} {short(o.planted_recovery - gj.planted_recovery):>8s}  {short(o.union_f1 - gj.union_f1):>8s}")
        c = load(pdir, f"C_{dz}_*.csv")
        if len(c):
            c["variant"] = c.apply(label, axis=1)
            r = c.groupby("variant")[["n_planted_found", "planted_recovery", "union_f1"]].mean()
            b = r.planted_recovery.idxmax()
            print(f"  reference GEMSS F3J (sec. 50.7): shipped mc/0.1 recovery {r.loc['mc/0.1', 'planted_recovery']:.3f}"
                  f" union-F1 {r.loc['mc/0.1', 'union_f1']:.3f}; best {b} {r.loc[b, 'planted_recovery']:.3f} /"
                  f" {r.loc[b, 'union_f1']:.3f}")


def _design(d):
    return np.where(d.structure == "distinct", "distinct",
                    np.where(d.structure == "equicorr", "equicorr",
                             "latr" + d.latent_rank.astype(str) + np.where(d.p > 200, "p" + d.p.astype(str), "")))


def _ci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def dconfirm(pdir, *_):
    """Sec. 50.16: confirmatory regime map. Every method's grid setting is chosen on seeds 1-25 (best seed-mean planted
    recovery among settings valid on every seed: G_*/H_* for the baselines and GEMSS at the shipped spike 0.1,
    I_*_GEMSS03 seeds 1-25 for GEMSS at spike 0.03) and evaluated on fresh seeds 26-50 (I_*). Readings fixed in
    sec. 50.16 before the results: the sec. 50.14 rule against GEMSS at spike 0.03 (primary) and at 0.1
    (replication of sec. 50.15), and the paired difference spike 0.03 - 0.1."""
    old = pd.concat([load(pdir, "G_*.csv"), load(pdir, "H_*.csv")], ignore_index=True)
    new = load(pdir, "I_*.csv")
    for x in (old, new):
        x["design"] = _design(x)
        ov = x.gemss_overrides.fillna("").astype(str)
        x["arm"] = np.where(x.method != "GEMSSjoint", x.method,
                            np.where(ov.str.contains("var_spike=0.03"), "GEMSS03", "GEMSS10"))
    S = pd.concat([old[old.seed <= 25], new[(new.seed <= 25) & (new.arm == "GEMSS03")]], ignore_index=True)
    E = new[new.seed >= 26]
    M = ["n_planted_found", "planted_recovery", "union_f1", "dissim"]
    verdicts = {}
    for dz in sorted(E.design.unique()):
        s, e = S[S.design == dz], E[E.design == dz]
        print(f"\n==== {dz}: evaluation rows per arm {e.groupby('arm').size().to_dict()}, seeds {e.seed.nunique()}")
        g = complete_grid(s.assign(method=s.arm), M)
        chosen = {a: g.loc[a].planted_recovery.idxmax() for a in g.index.get_level_values(0).unique()}
        ev = {}
        rows = []
        for a, hp in chosen.items():
            r = e[(e.arm == a) & (e.hp == hp)].set_index("seed")
            if r.planted_recovery.notna().sum() < e.seed.nunique():
                print(f"  {a}: setting {hp} incomplete on the evaluation seeds ({len(r)} rows), left out")
                continue
            ev[a] = r
            alt = e[e.arm == a].groupby("hp").planted_recovery.mean()
            rows.append(dict(arm=a, chosen_on_1_25=hp, **r[M].mean().round(3).to_dict(),
                             best_on_26_50=alt.idxmax() if len(alt) else ""))
        print(pd.DataFrame(rows).sort_values("planted_recovery", ascending=False).to_string(index=False))
        for ref in ("GEMSS03", "GEMSS10"):
            if ref not in ev:
                continue
            print(f"  paired vs {ref}: arm - {ref}, mean [95 % CI] wins/25: recovery | union-F1")
            lead, lose = True, False
            for a, r in ev.items():
                if a.startswith("GEMSS"):
                    continue
                dr, du = (r.planted_recovery - ev[ref].planted_recovery), (r.union_f1 - ev[ref].union_f1)
                (mr, lr, hr), (mu, lu, hu) = _ci(dr), _ci(du)
                lead &= hu < 0
                lose |= (lr > 0) or (lu > 0)
                print(f"    {a:7s} {mr:+.3f} [{lr:+.3f},{hr:+.3f}] {int((dr > 0).sum()):2d}  |  "
                      f"{mu:+.3f} [{lu:+.3f},{hu:+.3f}] {int((du > 0).sum()):2d}")
            verdicts[(dz, ref)] = "LOSES" if lose else ("LEADS" if lead else "level")
            print(f"  -> {ref} {verdicts[(dz, ref)]}")
        if "GEMSS03" in ev and "GEMSS10" in ev:
            dr = ev["GEMSS03"].planted_recovery - ev["GEMSS10"].planted_recovery
            du = ev["GEMSS03"].union_f1 - ev["GEMSS10"].union_f1
            (mr, lr, hr), (mu, lu, hu) = _ci(dr), _ci(du)
            verdicts[(dz, "03-10")] = (lr, hr, lu, hu, mr, mu)
            print(f"  spike 0.03 - 0.1: recovery {mr:+.3f} [{lr:+.3f},{hr:+.3f}]  union-F1 {mu:+.3f} [{lu:+.3f},{hu:+.3f}]")
    print("\n==== readings (sec. 50.16)")
    for ref in ("GEMSS03", "GEMSS10"):
        print(f"  {ref}: " + ", ".join(f"{dz} {v}" for (dz, r), v in verdicts.items() if r == ref))
    v3 = {dz: v for (dz, r), v in verdicts.items() if r == "GEMSS03"}
    if v3:
        ok = all(v3.get(dz) == "LEADS" for dz in ("equicorr", "latr5", "latr10")) and v3.get("latr2p1000") != "LOSES"
        print(f"  spike-0.03 map confirmed (equicorr, latr5, latr10 lead; p 1000 not lost): {'YES' if ok else 'NO'}")
    d = {dz: v for (dz, r), v in verdicts.items() if r == "03-10"}
    if d:
        worse = [dz for dz, (lr, hr, lu, hu, mr, mu) in d.items() if (hr < 0 and mr < -0.02) or (hu < 0 and mu < -0.02)]
        better = [dz for dz, (lr, hr, lu, hu, mr, mu) in d.items() if lr > 0 or lu > 0]
        print(f"  spike 0.03 vs 0.1: better on {better or 'none'}; worse by > 0.02 on {worse or 'none'} -> "
              f"{'supports 0.03 as default' if better and not worse else 'default stays open'}")


def _lat_list(v):
    return [float(t) for t in str(v).split(";")] if isinstance(v, str) and v else []


def _sup_list(v):
    return [set(map(int, t.split(","))) for t in str(v).split(";") if t]


def dlatent(pdir, *_):
    """Sec. 50.18: noise (and spike width) as per-component latents (J_<design>_<width>_<tau>.csv) vs unit-noise F3J
    at spike 0.03 and 0.1 (C_<design>_mc_*.csv), seeds 1-25, same data. Readings fixed in sec. 50.18 before the run:
    an arm FAILS a design if it is worse than the better unit-noise spike (chosen per design and metric by mean) by
    more than 0.02 with the paired 95 % CI excluding 0 (mean < -0.02 and upper bound < 0, the sec. 50.16 rule), on
    planted recovery or union-F1; it PASSES if it fails no design. Side readings: the noise each component settles at
    (components on a planted solution vs that solution's OLS residual variance) and, for 'free', the width from the
    two starts."""
    DES = ["distinct", "latr5", "latr10", "equicorr", "latr2p1000"]
    M = ["planted_recovery", "union_f1"]
    fails, better, seen = {}, {}, []
    for dz in DES:
        base = {s: load(pdir, f"C_{dz}_mc_{s}.csv").set_index("seed") for s in ("0.03", "0.1")}
        arms = {os.path.basename(f)[len(f"J_{dz}_"):-4]: pd.read_csv(f).set_index("seed")
                for f in sorted(glob.glob(os.path.join(pdir, f"J_{dz}_*.csv"))) if os.path.getsize(f) > 0}
        if not arms:
            continue
        seeds = base["0.1"].index
        best = {m: max(base, key=lambda s: base[s][m].mean()) for m in M}
        print(f"\n==== {dz}: better unit-noise spike: recovery {best['planted_recovery']}, union-F1 {best['union_f1']}")
        rows = [dict(arm=f"unit/{s}", **base[s][["n_planted_found"] + M].mean().round(3).to_dict()) for s in base]
        for a, r in arms.items():
            rows.append(dict(arm=a, seeds=len(r), **r[["n_planted_found"] + M].mean().round(3).to_dict()))
        print(pd.DataFrame(rows).to_string(index=False))
        print("  paired arm - better unit spike, mean [95 % CI] wins/25: recovery | union-F1 ; noise and width")
        for a, r in arms.items():
            if not r.index.equals(seeds) or r[M].isna().any().any():
                print(f"    {a:11s} incomplete ({len(r)} seeds), left out"); continue
            seen.append(a)
            out, fl, bt = [], False, False
            for m in M:
                dd = r[m] - base[best[m]][m]
                mm, lo, hi = _ci(dd)
                fl |= (hi < 0 and mm < -0.02); bt |= lo > 0
                out.append(f"{mm:+.3f} [{lo:+.3f},{hi:+.3f}] {int((dd > 0).sum()):2d}")
            fails[(a, dz)], better[(a, dz)] = fl, bt
            # noise: weighted median sigma^2_k / mean oracle per seed; components on a planted solution (Jaccard >= 0.8)
            # vs that solution's OLS residual variance; spike s.d. weighted median
            wm, on, sp = [], [], []
            for _, q in r.iterrows():
                s2, al, spk = map(np.asarray, (_lat_list(q.lat_sigma2), _lat_list(q.lat_alpha), _lat_list(q.lat_spike)))
                al = al[:len(s2)]
                o = np.asarray(_lat_list(q.oracle_each))
                srt = np.argsort(s2); cw = np.cumsum(al[srt]) / al.sum()
                wm.append(s2[srt][np.searchsorted(cw, 0.5)] / o.mean())
                srt2 = np.argsort(spk); cw2 = np.cumsum(al[srt2]) / al.sum(); sp.append(spk[srt2][np.searchsorted(cw2, 0.5)])
                pl = _sup_list(q.planted) if "planted" in q and isinstance(q.planted, str) else []
                for k, sup in enumerate(_sup_list(q.raw_supports)):
                    js = [len(sup & b) / len(sup | b) for b in pl]
                    if js and max(js) >= 0.8:
                        on.append(s2[k] / o[int(np.argmax(js))])
            onm = f"{np.median(on):.2f} (n {len(on)})" if on else "none"
            print(f"    {a:11s} {out[0]}  |  {out[1]}  {'FAIL' if fl else ('better' if bt else 'level')}"
                  f"   sigma2/oracle: weighted median {np.median(wm):.2f}, planted components {onm}; spike {np.median(sp):.3g}")
        # the noise effect at a fixed width: fixed/tau - unit/tau
        for s in ("0.03", "0.1"):
            a = f"fixed_{s}"
            if a in arms and arms[a].index.equals(seeds):
                (mr, lr, hr), (mu, lu, hu) = (_ci(arms[a][m] - base[s][m]) for m in M)
                print(f"  noise learned vs unit at spike {s}: recovery {mr:+.3f} [{lr:+.3f},{hr:+.3f}]  "
                      f"union-F1 {mu:+.3f} [{lu:+.3f},{hu:+.3f}]")
        if "free_0.03" in arms and "free_0.1" in arms:
            def ws(r):
                return r.apply(lambda q: np.average(np.log(_lat_list(q.lat_spike)),
                                                    weights=_lat_list(q.lat_alpha)[:len(_lat_list(q.lat_spike))]), axis=1)
            a3, a1 = ws(arms["free_0.03"]), ws(arms["free_0.1"])
            print(f"  free width (weighted geometric mean): start 0.03 -> {np.exp(a3.median()):.3g}, start 0.1 -> "
                  f"{np.exp(a1.median()):.3g}; median |log ratio| between starts {float((a3 - a1).abs().median()):.2f}")
    print("\n==== readings (sec. 50.18)")
    for a in sorted(set(seen)):
        f = [dz for (b, dz), v in fails.items() if b == a and v]
        bt = [dz for (b, dz), v in better.items() if b == a and v]
        n = sum(1 for (b, _) in fails if b == a)
        print(f"  {a:11s} designs {n}: fails {f or 'none'}; better on {bt or 'none'} -> "
              f"{'PASS' if not f and n == len(DES) else ('fails' if f else 'incomplete')}")


DEC_DES = ["distinct", "latr5", "latr10", "equicorr", "latr2p1000", "rq1"]
DEC_F3J = {"unit03": "F3J-0.03", "unit10": "F3J-0.1", "prop03": "F3J-prop0.03"}


def decide_candidates(pdir):
    """Sec. 50.20: evaluation rows (seeds 26-50) of the five candidate defaults per design, as {design: {cand: frame
    indexed by seed}}. Published code (GEMSSjoint) at spike 0.1 / 0.03: K chosen on seeds 1-25 by mean planted
    recovery among settings complete on every seed (G_/H_/I_/K_rq1_GEMSS* files, as sec. 50.16). F3J: K_<design>_*."""
    pub = pd.concat([load(pdir, g) for g in ("G_*.csv", "H_*.csv", "I_*.csv", "K_rq1_GEMSS*.csv")], ignore_index=True)
    pub = pub[pub.method == "GEMSSjoint"].copy()
    pub["design"] = _design(pub)
    pub.loc[pub.design == "latr2", "design"] = "rq1"
    ov = pub.gemss_overrides.fillna("").astype(str)
    pub["arm"] = np.where(ov.str.contains("var_spike=0.03"), "GEMSS-0.03", "GEMSS-0.1")
    out, chosen = {d: {} for d in DEC_DES}, {}
    for (dz, arm), x in pub.groupby(["design", "arm"]):
        if dz not in out:
            continue
        sel, ev = x[x.seed <= 25], x[x.seed >= 26]
        g = complete_grid(sel.assign(method=arm), ["planted_recovery", "union_f1"])
        if not len(g):
            continue
        hp = g.loc[arm].planted_recovery.idxmax()
        chosen[(dz, arm)] = hp
        out[dz][arm] = ev[ev.hp == hp].drop_duplicates("seed").set_index("seed").sort_index()
    for dz in DEC_DES:
        for tag, cand in DEC_F3J.items():
            f = os.path.join(pdir, f"K_{dz}_{tag}.csv")
            if os.path.exists(f) and os.path.getsize(f) > 0:
                out[dz][cand] = pd.read_csv(f).set_index("seed").sort_index()
    return out, chosen


def ddecide(pdir, *_):
    """Sec. 50.20: the default decided by data, rule fixed before the run. Per design and metric (planted recovery,
    union-F1) every candidate's deficit = mean of the paired difference (design's best candidate - candidate) over
    seeds 26-50. Worst case = the largest deficit over designs and metrics. The default is the candidate with the
    smallest worst case; among all candidates whose worst case is within 0.02 of that minimum, the one with the
    shortest mean fit time wins. A candidate incomplete on any design (not all 25 seeds) is excluded. Flag (not a
    selector): designs where the default is worse than the best by > 0.02 with the paired 95 % CI excluding 0."""
    M = ["planted_recovery", "union_f1"]
    C, chosen = decide_candidates(pdir)
    seeds = list(range(26, 51))
    cands = sorted({c for d in C.values() for c in d})
    complete = [c for c in cands if all(c in C[d] and list(C[d][c].index) == seeds and C[d][c][M].notna().all().all()
                                        for d in DEC_DES)]
    for c in cands:
        if c not in complete:
            miss = [d for d in DEC_DES if c not in C[d] or list(C[d][c].index) != seeds or C[d][c][M].isna().any().any()]
            print(f"  EXCLUDED (incomplete): {c} on {miss}")
    print("  published code, K chosen on seeds 1-25: " + ", ".join(f"{d}/{a}: {h}" for (d, a), h in sorted(chosen.items())))
    deficit, flag, secs = {c: [] for c in complete}, {c: [] for c in complete}, {}
    for dz in DEC_DES:
        print(f"\n==== {dz} (seeds 26-50)")
        rows = [dict(candidate=c, **C[dz][c][["n_planted_found"] + M].mean().round(3).to_dict(),
                     fit_s=round(float(C[dz][c].fit_seconds.mean()), 1)) for c in complete]
        print(pd.DataFrame(rows).to_string(index=False))
        for m in M:
            best = max(complete, key=lambda c: C[dz][c][m].mean())
            for c in complete:
                d = C[dz][best][m] - C[dz][c][m]
                mm, lo, hi = _ci(d) if c != best else (0.0, 0.0, 0.0)
                deficit[c].append((mm, dz, m))
                if mm > 0.02 and lo > 0:
                    flag[c].append(f"{dz} {m} {mm:.3f} [{lo:.3f},{hi:.3f}]")
            print(f"  best on {m}: {best}; deficits " + ", ".join(f"{c} {deficit[c][-1][0]:.3f}" for c in complete))
    for c in complete:
        secs[c] = float(np.mean([C[d][c].fit_seconds.mean() for d in DEC_DES]))
    worst = {c: max(deficit[c]) for c in complete}
    print("\n==== decision (sec. 50.20)")
    for c in sorted(complete, key=lambda c: worst[c][0]):
        w = worst[c]
        print(f"  {c:13s} worst-case deficit {w[0]:.3f} ({w[1]}, {w[2]}); mean fit {secs[c]:.1f} s; "
              f"> 0.02 with CI excluding 0: {flag[c] or 'none'}")
    if complete:
        wmin = min(worst[c][0] for c in complete)
        near = [c for c in complete if worst[c][0] <= wmin + 0.02]
        win = min(near, key=lambda c: secs[c])
        print(f"  within 0.02 of the smallest worst case ({wmin:.3f}): {near}")
        print(f"  -> DEFAULT: {win}" + (" (fit-time tie-break)" if len(near) > 1 else "") +
              (f"; flag: {flag[win]}" if flag[win] else "; no flag"))


UNIT_MULT = ["0.1", "0.3", "3", "10"]


def dunits(pdir, *_):
    """Sec. 50.22: the units test, seeds 26-50, six designs. Readings fixed before the run:
    (a) units matter for F3J spike 0.03 / unit noise if y x c (c in 0.1, 0.3, 3, 10; L_<d>_unit03_x<c>) is worse than
        y x 1 (K_<d>_unit03) by more than 0.02 with the paired 95 % CI excluding 0 (mean < -0.02, upper bound < 0) on
        planted recovery or union-F1, on some design;
    (b) between the unit-free candidates, F3J 0.03 on y / sd(y) (L_<d>_unit03_std) and the width proportional to the
        learned noise on y / sd(y) (L_<d>_prop03_std): the sec. 50.20 worst-case rule; if their worst cases are within
        0.02, the adaptive one wins (the user's principle, recorded before the run)."""
    M = ["planted_recovery", "union_f1"]
    rd = lambda f: pd.read_csv(os.path.join(pdir, f)).set_index("seed").sort_index()
    seeds = list(range(26, 51))
    print("==== (a) F3J spike 0.03, unit noise: y x c minus y x 1, mean [95 % CI]: recovery | union-F1")
    matter = []
    for dz in DEC_DES:
        base = rd(f"K_{dz}_unit03.csv")
        line = []
        for c in UNIT_MULT + ["std"]:
            x = rd(f"L_{dz}_unit03_{'std' if c == 'std' else 'x' + c}.csv")
            assert list(x.index) == seeds and list(base.index) == seeds, (dz, c)
            out = []
            for m in M:
                mm, lo, hi = _ci(x[m] - base[m])
                cost = mm < -0.02 and hi < 0
                if cost and c != "std":
                    matter.append(f"{dz} x{c} {m} {mm:+.3f} [{lo:+.3f},{hi:+.3f}]")
                out.append(f"{mm:+.3f}{'!' if cost else ('*' if (lo > 0 or hi < 0) else ' ')}")
            line.append(f"{('x' + c) if c != 'std' else 'std':>5s} {out[0]}|{out[1]}")
        print(f"  {dz:11s} " + "   ".join(line))
    print("  ('!' = worse by > 0.02 with CI excluding 0; '*' = CI excludes 0; std = y / sd(y), shown for reference)")
    print(f"  -> (a) units matter for the fixed method: {'YES' if matter else 'NO'}" + (f": {matter}" if matter else ""))
    print("\n==== (b) unit-free candidates (y / sd(y)), sec. 50.20 rule; adaptive wins within 0.02")
    C = {"F3J-0.03-std": {d: rd(f"L_{d}_unit03_std.csv") for d in DEC_DES},
         "prop0.03-std": {d: rd(f"L_{d}_prop03_std.csv") for d in DEC_DES}}
    ref = {d: rd(f"K_{d}_unit03.csv") for d in DEC_DES}
    deficit, flag = {c: [] for c in C}, {c: [] for c in C}
    for dz in DEC_DES:
        rows = [dict(candidate=c, **C[c][dz][["n_planted_found"] + M].mean().round(3).to_dict(),
                     fit_s=round(float(C[c][dz].fit_seconds.mean()), 1)) for c in C]
        rows.append(dict(candidate="(ref) F3J-0.03 raw y", **ref[dz][["n_planted_found"] + M].mean().round(3).to_dict(),
                         fit_s=round(float(ref[dz].fit_seconds.mean()), 1)))
        print(f"  -- {dz}\n" + pd.DataFrame(rows).to_string(index=False))
        for m in M:
            best = max(C, key=lambda c: C[c][dz][m].mean())
            for c in C:
                mm, lo, hi = _ci(C[best][dz][m] - C[c][dz][m]) if c != best else (0.0, 0.0, 0.0)
                deficit[c].append((mm, dz, m))
                if mm > 0.02 and lo > 0:
                    flag[c].append(f"{dz} {m} {mm:.3f} [{lo:.3f},{hi:.3f}]")
        d = C["prop0.03-std"][dz][M] - C["F3J-0.03-std"][dz][M]
        print("  prop - F3J (paired): " + " | ".join(f"{m} {_ci(d[m])[0]:+.3f} [{_ci(d[m])[1]:+.3f},{_ci(d[m])[2]:+.3f}]" for m in M))
    worst = {c: max(deficit[c]) for c in C}
    for c in C:
        print(f"  {c:13s} worst-case deficit {worst[c][0]:.3f} ({worst[c][1]}, {worst[c][2]}); flags: {flag[c] or 'none'}")
    wd = worst["prop0.03-std"][0] - worst["F3J-0.03-std"][0]
    win = "prop0.03-std" if wd <= 0.02 else "F3J-0.03-std"
    print(f"  -> (b) {win} (worst-case difference prop - F3J = {wd:+.3f}; adaptive wins within 0.02)")


RATIO_ARMS = ["def", "sc0.5", "sc2", "ratio_pc", "ratio_sh", "scale_sh", "both_sh"]
RATIO_ADAPTIVE = {"ratio_pc", "ratio_sh", "scale_sh", "both_sh"}
RATIO_SHARED = {"ratio_sh", "scale_sh", "both_sh"}


def dratio(pdir, *_):
    """Sec. 50.24: the (scale, ratio) map on y / sd(y), fresh seeds 51-75, six designs. Arms: def (sigma = sd y, ratio
    0.03), sc0.5 / sc2 (sigma = 0.5 / 2 sd y, ratio 0.03), ratio_pc / ratio_sh (sigma = sd y, ratio learned per
    component / shared), scale_sh (sigma learned shared, ratio 0.03), both_sh (sigma and ratio learned, shared).
    Rule fixed before the run: worst-case deficit (sec. 50.20). Among arms within 0.02 of the smallest worst case, an
    adaptive arm beats a fixed one, a shared adaptive arm beats a per-component one, then the smallest worst case."""
    M = ["planted_recovery", "union_f1"]
    seeds = list(range(51, 76))
    C = {a: {} for a in RATIO_ARMS}
    for a in RATIO_ARMS:
        for d in DEC_DES:
            f = os.path.join(pdir, f"M_{d}_{a}.csv")
            if os.path.exists(f) and os.path.getsize(f) > 0:
                C[a][d] = pd.read_csv(f).set_index("seed").sort_index()
    arms = [a for a in RATIO_ARMS if all(d in C[a] and list(C[a][d].index) == seeds and C[a][d][M].notna().all().all()
                                         for d in DEC_DES)]
    for a in RATIO_ARMS:
        if a not in arms:
            print(f"  EXCLUDED (incomplete): {a}")

    def learned(x):
        if "lat_ratio" not in x or not isinstance(x.lat_ratio.iloc[0], str) or not x.lat_ratio.iloc[0]:
            return ""
        g = lambda q, c: float(np.exp(np.average(np.log(np.array(q[c].split(";"), float)),
                                                 weights=np.array(q.lat_alpha.split(";"), float)[:len(q[c].split(";"))])))
        r = x.apply(lambda q: g(q, "lat_ratio"), axis=1); sg = x.apply(lambda q: g(q, "lat_sigma2") ** 0.5, axis=1)
        return f"ratio {r.median():.3f} [{r.quantile(.1):.3f}-{r.quantile(.9):.3f}], sigma/sd(y) {sg.median():.2f}"
    deficit, flag = {a: [] for a in arms}, {a: [] for a in arms}
    for dz in DEC_DES:
        print(f"\n==== {dz} (seeds 51-75, y / sd(y))")
        rows = [dict(arm=a, **C[a][dz][["n_planted_found"] + M].mean().round(3).to_dict(),
                     fit_s=round(float(C[a][dz].fit_seconds.mean()), 1), learned=learned(C[a][dz])) for a in arms]
        print(pd.DataFrame(rows).to_string(index=False))
        for m in M:
            best = max(arms, key=lambda a: C[a][dz][m].mean())
            for a in arms:
                mm, lo, hi = _ci(C[best][dz][m] - C[a][dz][m]) if a != best else (0.0, 0.0, 0.0)
                deficit[a].append((mm, dz, m))
                if mm > 0.02 and lo > 0:
                    flag[a].append(f"{dz} {m} {mm:.3f} [{lo:.3f},{hi:.3f}]")
        if "def" in arms:
            for a in arms:
                if a == "def":
                    continue
                dd = C[a][dz][M] - C["def"][dz][M]
                print(f"  {a:9s} - def: " + " | ".join(f"{_ci(dd[m])[0]:+.3f} [{_ci(dd[m])[1]:+.3f},{_ci(dd[m])[2]:+.3f}]" for m in M))
    worst = {a: max(deficit[a]) for a in arms}
    print("\n==== decision (sec. 50.24)")
    for a in sorted(arms, key=lambda a: worst[a][0]):
        kind = ("adaptive, shared" if a in RATIO_SHARED else "adaptive, per-component") if a in RATIO_ADAPTIVE else "fixed"
        print(f"  {a:9s} ({kind:23s}) worst-case deficit {worst[a][0]:.3f} ({worst[a][1]}, {worst[a][2]}); flags: {flag[a] or 'none'}")
    if arms:
        W = min(worst[a][0] for a in arms)
        near = [a for a in arms if worst[a][0] <= W + 0.02]
        pool = [a for a in near if a in RATIO_ADAPTIVE] or near
        if any(a in RATIO_SHARED for a in pool):
            pool = [a for a in pool if a in RATIO_SHARED or a not in RATIO_ADAPTIVE]
        win = min(pool, key=lambda a: worst[a][0])
        print(f"  within 0.02 of the smallest worst case ({W:.3f}): {near}; preference pool: {pool}")
        print(f"  -> WINNER: {win}" + (f"; flag: {flag[win]}" if flag[win] else "; no flag"))
    if "def" in arms:
        print("\n==== default on fresh seeds 51-75 vs seeds 26-50 (L_*_unit03_std), descriptive")
        for dz in DEC_DES:
            f = os.path.join(pdir, f"L_{dz}_unit03_std.csv")
            old = pd.read_csv(f)[M].mean() if os.path.exists(f) else pd.Series({m: np.nan for m in M})
            new = C["def"][dz][M].mean()
            print(f"  {dz:11s} 26-50: {old.iloc[0]:.3f} / {old.iloc[1]:.3f}   51-75: {new.iloc[0]:.3f} / {new.iloc[1]:.3f}")


FAC_ST, FAC_P, FAC_S = ["lat", "equi", "dist"], ["200", "1000", "5000"], ["0", "0.3", "1"]
FAC_C = ["def", "scale_sh", "ratio_sh"]


def dfactorial(pdir, *_):
    _factorial(pdir, "N", list(range(76, 101)), FAC_C, (("ratio_sh", "lat_ratio"), ("scale_sh", "lat_sigma2")), "50.26")


CLS_C = ["fix03", "fix10", "ratio_sh"]


def dcls(pdir, *_):
    """Sec. 50.30: classification (Bernoulli likelihood) on the sec. 50.26 factorial: structure {latent r2, equicorr,
    distinct} x p {200, 1000, 5000} x label noise s {0, 0.3, 1} (response noise s * sd before the generators' median
    threshold), n 100, candidates fix03 / fix10 (fixed spike s.d. 0.03 / 0.1 on the logit scale) / ratio_sh (the
    adopted method: sigma fixed at 1, spike s.d. learned and shared), fresh seeds 126-150. Readings fixed before the
    run: as sec. 50.26 (flag > 0.02, failure > 0.05, each with the CI excluding 0; H1 if some candidate has no failure,
    adaptive-shared first; otherwise H2 with the failure map)."""
    _factorial(pdir, "P", list(range(126, 151)), CLS_C, (("ratio_sh", "lat_ratio"),), "50.30")


CLSN_N = ["100", "400", "1000"]


def dclsn(pdir, *_):
    """Sec. 50.32: classification sample-size sweep at p 200: structure x n {100, 400, 1000} x label noise s {0, 0.3, 1},
    the sec. 50.30 candidates, seeds 126-150. n 100 = the sec. 50.30 p-200 cells (P_*), n 400 / 1000 = Q_*.
    Separability of every dataset (diagnostics/separability.py, computed before the run) is read from
    <pdir>/SEP_p200.csv. Readings fixed before the run:
    (1) method: the sec. 50.26 rule over all 27 cells, and over the 18 new cells (n 400, 1000).
    (2) separability: a cell is NS (not separable) if <= 10 % of its datasets are separable, SEP if >= 90 %. In order:
        'neither'      ratio_sh fails in at least one NS cell: separability does not explain the loss;
        'sample size'  otherwise, ratio_sh has no failure in any n-1000 cell, separable or not: the loss fades with n;
        'separability' otherwise, ratio_sh fails in at least one SEP cell at n 1000: same n, so n cannot explain it;
        anything else: described, no claim.
    fix03's failures in NS cells are reported (fixed 0.03 not enough where labels are not separable)."""
    fname = lambda st, n, sn, c: (f"P_{st}_p200_s{sn}_{c}.csv" if n == "100" else f"Q_{st}_n{n}_s{sn}_{c}.csv")
    cands, fails, deficit = _factorial(pdir, "PQ", list(range(126, 151)), CLS_C, (("ratio_sh", "lat_ratio"),),
                                       "50.32, all 27 cells", mid=("n", CLSN_N), fname=fname)
    if not cands:
        return
    new = {c: [f for f in fails[c] if f[1] != "100"] for c in cands}
    ok = [c for c in cands if not new[c]]
    print(f"\n  over n 400 / 1000 only (18 cells): candidates without failure {ok}; failures "
          + "; ".join(f"{c} {len(new[c])}" for c in cands))
    sp = pd.read_csv(os.path.join(pdir, "SEP_p200.csv"))
    sp["st"] = sp.structure.map({"latent": "lat", "equicorr": "equi", "distinct": "dist"})
    sp["sk"] = sp.s.map(lambda v: f"{v:g}")
    frac = sp.groupby(["st", "n", "sk"]).separable.mean()
    cls = {}
    for st in FAC_ST:
        for n in CLSN_N:
            for sn in FAC_S:
                f = frac.get((st, int(n), sn), np.nan)
                cls[(st, n, sn)] = "NS" if f <= 0.1 else ("SEP" if f >= 0.9 else "MIX")
    print("\n==== separability (share of separable datasets; NS <= 0.1, SEP >= 0.9)")
    for st in FAC_ST:
        print(f"  {st:4s} " + "   ".join(f"n {n} s {sn}: {frac.get((st, int(n), sn), np.nan):.2f} {cls[(st, n, sn)]}"
                                        for n in CLSN_N for sn in FAC_S))
    print("\n==== mean deficit to the cell's best by separability class at n 1000 (recovery | union-F1), descriptive")
    for k in ("SEP", "NS", "MIX"):
        cells = [c3 for c3, v in cls.items() if v == k and c3[1] == "1000"]
        if not cells:
            continue
        out = []
        for c in cands:
            dr = [d for d, kk, m in deficit[c] if kk in cells and m == "planted_recovery"]
            du = [d for d, kk, m in deficit[c] if kk in cells and m == "union_f1"]
            out.append(f"{c} {np.mean(dr):.3f} | {np.mean(du):.3f}")
        print(f"  {k:3s} ({len(cells)} cells)  " + "    ".join(out))
    cell_fail = lambda c: {f[:3] for f in fails.get(c, [])}
    rf = cell_fail("ratio_sh")
    ns = [k for k, v in cls.items() if v == "NS"]
    sep1000 = [k for k, v in cls.items() if v == "SEP" and k[1] == "1000"]
    print("\n==== reading (2), separability (sec. 50.32)")
    print(f"  ratio_sh failing cells: {sorted(rf)}")
    print(f"  NS cells {sorted(ns)}; SEP cells at n 1000 {sorted(sep1000)}")
    if "ratio_sh" not in cands:
        print("  ratio_sh incomplete: no reading")
    elif rf & set(ns):
        print(f"  'neither': ratio_sh fails in NS cells {sorted(rf & set(ns))}; separability does not explain the loss")
    elif not any(k[1] == "1000" for k in rf):
        print("  'sample size': ratio_sh has no failure at n 1000, separable or not; the loss fades with n")
    elif rf & set(sep1000):
        print(f"  'separability': no failure in NS cells; fails in SEP cells at n 1000 {sorted(rf & set(sep1000))}")
    else:
        print("  other pattern: no claim (see the failing cells above)")
    if "fix03" in cands:
        f3 = cell_fail("fix03") & set(ns)
        print(f"  fix03 failures in NS cells: {sorted(f3) or 'none'}")


INFO_REG_N = ["25", "50", "100", "400", "1000"]


def dinfo(pdir, *_):
    """Sec. 50.34: is the learned classification spike wide because a binary label carries less information?
    S_cls_<st>_n<n>_s<s>.csv: ratio_sh on the 27 classification cells at p 200 (n 100 / 400 / 1000), rerun with
    lat_info = mean_j sum_i w_i x_ij^2 at the fit (w_i = p_i (1 - p_i)). S_reg_<st>_n<n>_s<s>.csv: the adopted
    regression method (y / sd(y), ratio learned and shared) on the same generator, structure and response noise,
    n in INFO_REG_N (w_i = 1 / sigma^2). Seeds 126-150. Readings fixed before the run:
    - check: the classification reruns reproduce the stored ratio_sh fits (P_ / Q_): spike and union-F1 per seed.
    - regression curve per (structure, noise): median log spike against median log information per n,
      interpolated piecewise-linearly in log-log; outside the regression range, the end segment is extended and the
      cell is marked extrapolated.
    - per classification cell: corrected gap = median over datasets of spike / regression curve at that dataset's
      information; raw gap = median over datasets of spike / regression spike on the same dataset at the same n
      (n 100 / 400 / 1000; regression run on the same seeds).
    - PASS if the corrected gap is within a factor 1.5 (|log gap| <= log 1.5) in at least 22 of the 27 cells
      (80 %); otherwise FAIL. Reported: how many cells are extrapolated, and the spread of log gaps, raw vs corrected."""
    seeds = list(range(126, 151))
    first = lambda v: float(str(v).split(";")[0])
    rd = lambda f: pd.read_csv(os.path.join(pdir, f)).set_index("seed").sort_index()
    ok = True
    C, Rg = {}, {}
    for st in FAC_ST:
        for sn in FAC_S:
            for n in CLSN_N:
                C[(st, n, sn)] = rd(f"S_cls_{st}_n{n}_s{sn}.csv")
                old = rd(f"P_{st}_p200_s{sn}_ratio_sh.csv" if n == "100" else f"Q_{st}_n{n}_s{sn}_ratio_sh.csv")
                a, b = C[(st, n, sn)], old
                if list(a.index) != seeds or list(b.index) != seeds:
                    print(f"  INCOMPLETE {st} n {n} s {sn}"); ok = False; continue
                ds = max(abs(first(x) - first(y)) for x, y in zip(a.lat_ratio, b.lat_ratio))
                du = float((a.union_f1 - b.union_f1).abs().max())
                if ds > 1e-6 or du > 1e-9:
                    print(f"  NOT REPRODUCED {st} n {n} s {sn}: max |d spike| {ds:.2e}, max |d union-F1| {du:.2e}")
                    ok = False
            for n in INFO_REG_N:
                Rg[(st, n, sn)] = rd(f"S_reg_{st}_n{n}_s{sn}.csv")
    print(f"==== check: classification reruns reproduce the stored fits: {'yes' if ok else 'NO (see above)'}")
    rows, gaps, raws, extra = [], [], [], 0
    for st in FAC_ST:
        for sn in FAC_S:
            li = np.array([np.log(Rg[(st, n, sn)].lat_info.astype(float)).median() for n in INFO_REG_N])
            ls = np.array([np.log(Rg[(st, n, sn)].lat_ratio.map(first)).median() for n in INFO_REG_N])
            o = np.argsort(li); li, ls = li[o], ls[o]

            def curve(x):
                if x < li[0]:
                    return ls[0] + (ls[1] - ls[0]) / (li[1] - li[0]) * (x - li[0])
                if x > li[-1]:
                    return ls[-1] + (ls[-1] - ls[-2]) / (li[-1] - li[-2]) * (x - li[-1])
                return float(np.interp(x, li, ls))
            for n in CLSN_N:
                c = C[(st, n, sn)]
                lsc = np.log(c.lat_ratio.map(first).values)
                lic = np.log(c.lat_info.astype(float).values)
                g = np.median(lsc - np.array([curve(x) for x in lic]))
                r = Rg[(st, n, sn)]
                raw = np.median(lsc - np.log(r.lat_ratio.map(first).values))
                ex = not (li[0] <= np.median(lic) <= li[-1])
                extra += ex
                gaps.append(g); raws.append(raw)
                rows.append(dict(structure=st, n=int(n), s=float(sn),
                                 cls_spike=round(float(np.exp(np.median(lsc))), 4),
                                 wbar=round(float(c.lat_wbar.astype(float).median()), 4),
                                 cls_info=round(float(np.exp(np.median(lic))), 1),
                                 reg_spike_same_n=round(float(np.exp(np.median(np.log(r.lat_ratio.map(first).values)))), 4),
                                 reg_info_same_n=round(float(r.lat_info.astype(float).median()), 1),
                                 raw_gap=round(float(np.exp(raw)), 2), corrected_gap=round(float(np.exp(g)), 2),
                                 extrapolated=ex))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n==== regression curve (median spike at median information per n)")
    for st in FAC_ST:
        for sn in FAC_S:
            print(f"  {st:4s} s {sn:3s}  " + "   ".join(
                f"n {n}: I {Rg[(st, n, sn)].lat_info.astype(float).median():.0f}, "
                f"{np.exp(np.log(Rg[(st, n, sn)].lat_ratio.map(first)).median()):.4f}" for n in INFO_REG_N))
    g = np.array(gaps); within = int(np.sum(np.abs(g) <= np.log(1.5)))
    print(f"\n==== spread of log gaps across the 27 cells: raw sd {np.std(raws):.2f} (median gap "
          f"{np.exp(np.median(raws)):.2f}), corrected sd {np.std(g):.2f} (median gap {np.exp(np.median(g)):.2f}); "
          f"extrapolated cells {extra}")
    print(f"==== reading (sec. 50.34): corrected gap within a factor 1.5 in {within} / 27 cells (pass needs 22) -> "
          f"{'PASS' if within >= 22 else 'FAIL'}")


ORC_N, ORC_S = ["100", "400", "1000"], ["0.3", "1"]


def doracle(pdir, *_):
    """Sec. 50.36: does the regression method work because sigma = sd(y) overstates the noise? V_reg_<st>_n<n>_s<s>:
    the adopted regression method (ratio learned and shared) with sigma fixed at the oracle noise (mean OLS residual
    variance of the planted solutions), against S_reg_* (sigma = sd(y), sec. 50.34) on the same datasets; p 200,
    n 100 / 400 / 1000, response noise 0.3 / 1, seeds 126-150. Spike width = the absolute spike s.d. (lat_spike, in
    y / sd(y) units); the ratio r = spike / sigma rises mechanically when sigma falls and is descriptive only.
    Readings fixed in the brief (before the pilot):
    (a) widening: median over datasets of spike(oracle) / spike(default) >= 1.5 in at least 15 of 18 cells (80 %);
    (b) selection drop: union-F1 or planted recovery lower under the oracle, paired 95 % CI excluding 0, in at least
        9 of 18 cells.
    SUPPORTED if (a) and (b); NOT SUPPORTED if (a) fails; PARTIAL if (a) holds without (b). Descriptive: Spearman
    correlation across cells of the widening with the overstatement factor 1 / oracle variance."""
    from scipy.stats import spearmanr
    seeds = list(range(126, 151))
    first = lambda v: float(str(v).split(";")[0])
    rd = lambda f: pd.read_csv(os.path.join(pdir, f)).set_index("seed").sort_index()
    rows, widen, drop, facs, wid = [], 0, 0, [], []
    for st in FAC_ST:
        for sn in ORC_S:
            for n in ORC_N:
                o, d = rd(f"V_reg_{st}_n{n}_s{sn}.csv"), rd(f"S_reg_{st}_n{n}_s{sn}.csv")
                if list(o.index) != seeds or list(d.index) != seeds:
                    print(f"  INCOMPLETE {st} n {n} s {sn}"); return
                so, sd_ = o.lat_spike.map(first), d.lat_spike.map(first)
                w = float(np.exp(np.median(np.log(so.values / sd_.values))))
                cu = _ci(d.union_f1 - o.union_f1); cr = _ci(d.planted_recovery - o.planted_recovery)
                dr = (cu[1] > 0) or (cr[1] > 0)
                widen += w >= 1.5; drop += dr
                fac = float(np.median(1.0 / o.oracle_var)); facs.append(fac); wid.append(np.log(w))
                rows.append(dict(structure=st, n=int(n), s=float(sn), overstatement=round(fac, 1),
                                 spike_default=round(float(sd_.median()), 4), spike_oracle=round(float(so.median()), 4),
                                 widening=round(w, 2), ratio_oracle=round(float(o.lat_ratio.map(first).median()), 4),
                                 uF1_default=round(d.union_f1.mean(), 3), uF1_oracle=round(o.union_f1.mean(), 3),
                                 uF1_drop=f"{cu[0]:.3f} [{cu[1]:.3f}, {cu[2]:.3f}]",
                                 rec_drop=f"{cr[0]:.3f} [{cr[1]:.3f}, {cr[2]:.3f}]", selection_drop=dr))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    rho = spearmanr(facs, wid)
    print(f"\n==== (a) widening >= 1.5x in {widen} / 18 cells (needs 15); (b) selection drop in {drop} / 18 cells "
          f"(needs 9); widening vs overstatement: Spearman {rho.statistic:.2f} (p {rho.pvalue:.3f})")
    verdict = ("SUPPORTED" if widen >= 15 and drop >= 9 else "PARTIAL (widens, selection not lower)" if widen >= 15
               else "NOT SUPPORTED (the spike does not widen)")
    print(f"==== reading (sec. 50.36): {verdict}")


def _factorial(pdir, prefix, seeds, cand_all, learned, sec, mid=("p", FAC_P), fname=None):
    """Sec. 50.26: factorial structure {latent r2, equicorr, distinct} x p {200, 1000, 5000} x response noise s {0, 0.3,
    1} (27 cells), candidates def / scale_sh / ratio_sh (sec. 50.25) on y / sd(y), fresh seeds 76-100. Readings fixed
    before the run. Per cell and metric (planted recovery, union-F1): deficit to the cell's best candidate (paired).
    FLAG: > 0.02 with the 95 % CI excluding 0 (reported; with 54 comparisons per candidate some are expected by chance).
    FAILURE: > 0.05 with the CI excluding 0 (the reading). H1 holds over this range if some candidate has no failure in
    any cell; then the recommended candidate is, among those, adaptive-shared before fixed (sec. 50.24), then the
    smaller worst-case deficit over all cells. Otherwise H2: the failure map by factor level.
    Sec. 50.32: the middle factor can be n instead of p (mid = (name, levels), fname(st, level, s, c) -> file name);
    returns (candidates, failures, deficits) for readings built on top."""
    M = ["planted_recovery", "union_f1"]
    mname, mlev = mid
    fname = fname or (lambda st, p, sn, c: f"{prefix}_{st}_p{p}_s{sn}_{c}.csv")
    cells = [(st, p, sn) for st in FAC_ST for p in mlev for sn in FAC_S]
    D = {}
    for st, p, sn in cells:
        for c in cand_all:
            f = os.path.join(pdir, fname(st, p, sn, c))
            if os.path.exists(f) and os.path.getsize(f) > 0:
                D[(st, p, sn, c)] = pd.read_csv(f).set_index("seed").sort_index()
    cands = [c for c in cand_all if all((st, p, sn, c) in D and list(D[(st, p, sn, c)].index) == seeds
                                        and D[(st, p, sn, c)][M].notna().all().all() for st, p, sn in cells)]
    for c in cand_all:
        if c not in cands:
            miss = [k[:3] for k in cells if (*k, c) not in D or list(D[(*k, c)].index) != seeds]
            print(f"  EXCLUDED (incomplete): {c} on {miss[:6]}{' ...' if len(miss) > 6 else ''}")
    if not cands:
        return [], {}, {}
    rows, deficit, flags, fails = [], {c: [] for c in cands}, {c: [] for c in cands}, {c: [] for c in cands}
    for st, p, sn in cells:
        row = {"structure": st, mname: int(p), "s": float(sn)}
        for m in M:
            best = max(cands, key=lambda c: D[(st, p, sn, c)][m].mean())
            for c in cands:
                row[f"{c}:{'rec' if m == 'planted_recovery' else 'uF1'}"] = round(D[(st, p, sn, c)][m].mean(), 3)
                mm, lo, hi = _ci(D[(st, p, sn, best)][m] - D[(st, p, sn, c)][m]) if c != best else (0.0, 0.0, 0.0)
                deficit[c].append((mm, (st, p, sn), m))
                if mm > 0.02 and lo > 0:
                    flags[c].append((st, p, sn, m, round(mm, 3)))
                if mm > 0.05 and lo > 0:
                    fails[c].append((st, p, sn, m, round(mm, 3)))
        row["best_rec"] = round(max(D[(st, p, sn, c)].planted_recovery.mean() for c in cands), 3)
        rows.append(row)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n==== per-factor mean deficit to the cell's best (recovery | union-F1), descriptive")
    for fac, idx, levels in (("structure", 0, FAC_ST), (mname, 1, mlev), ("noise s", 2, FAC_S)):
        for lv in levels:
            out = []
            for c in cands:
                dr = [d for d, k, m in deficit[c] if k[idx] == lv and m == "planted_recovery"]
                du = [d for d, k, m in deficit[c] if k[idx] == lv and m == "union_f1"]
                out.append(f"{c} {np.mean(dr):.3f} | {np.mean(du):.3f}")
            print(f"  {fac:9s} {lv:5s}  " + "    ".join(out))
    print("\n==== where the learned values land (median over seeds [10 %, 90 %]; y / sd(y), so sigma2 is in var(y) units)")
    first = lambda s: np.array([float(str(v).split(";")[0]) for v in s if str(v) not in ("nan", "")])
    for c, col in learned:
        if c not in cands:
            continue
        for st in FAC_ST:
            for sn in FAC_S:
                out = []
                for p in mlev:
                    v = first(D[(st, p, sn, c)][col])
                    out.append(f"{mname} {p}: {np.median(v):.4f} [{np.percentile(v, 10):.4f}, {np.percentile(v, 90):.4f}]")
                print(f"  {c:9s} {col:10s} {st:4s} s {sn:3s}  " + "   ".join(out))
    print("\n==== flags (> 0.02, CI excluding 0) and failures (> 0.05, CI excluding 0)")
    for c in cands:
        w = max(deficit[c])
        print(f"  {c:9s} worst-case deficit {w[0]:.3f} {w[1]} {w[2]}; flags {len(flags[c])}; failures {len(fails[c])}: {fails[c] or 'none'}")
    ok = [c for c in cands if not fails[c]]
    print(f"\n==== reading (sec. {sec})")
    if ok:
        pref = [c for c in ok if c in RATIO_SHARED] or ok
        win = min(pref, key=lambda c: max(deficit[c])[0])
        print(f"  H1 holds over this range: candidates without failure {ok} -> recommended {win}")
    else:
        print("  H2: every candidate fails somewhere. Failure map by factor level (cells with a failure / cells):")
        for c in cands:
            for fac, idx, levels in (("structure", 0, FAC_ST), (mname, 1, mlev), ("noise s", 2, FAC_S)):
                cnt = {lv: len({f[:3] for f in fails[c] if f[idx] == lv}) for lv in levels}
                print(f"    {c:9s} {fac:9s} " + ", ".join(f"{lv}: {cnt[lv]}/9" for lv in levels))
        for st, p, sn in cells:
            good = [c for c in cands if not any(f[:3] == (st, p, sn) for f in fails[c])]
            print(f"    cell {st:4s} {mname} {p:4s} s {sn:3s}: candidates without failure {good}")
    return cands, fails, deficit


NS_ST, NS_N, NS_S = ["lat", "equi", "dist"], ["50", "200", "500"], ["0.3", "1"]


def dnsweep(pdir, *_):
    """Sec. 50.28: sample-size sweep at p 1000. Structure {latent r2, equicorr, distinct} x n {50, 200, 500} x response
    noise s {0.3, 1} (18 cells), candidates def / scale_sh / ratio_sh on y / sd(y), fresh seeds 101-125. Readings fixed
    before the run.
    (1) Method: per cell and metric the paired deficit to the cell's best; flag > 0.02 and failure > 0.05, each with the
        95 % CI excluding 0 (as sec. 50.26). H1 over this range if some candidate has no failure in any cell, else H2
        with the failure map by factor level.
    (2) What the learned ratio follows: OLS of log(ratio) on structure intercepts + b log p + c log n over all ratio_sh
        fits at s 0.3 / 1 (these cells at p 1000, plus the sec. 50.26 cells at n 100, p 200 / 1000 / 5000); 95 % CIs by a
        bootstrap that resamples fits within each cell. A prediction is consistent if the CI comes within 0.1 of it (the
        seed spread is tiny, so the CI alone would reject any slightly misspecified form; 0.1 is under half the smallest
        gap between predictions). p alone: c = 0; p / n: b + c = 0; the per-coefficient noise floor (proportional to
        n^-1/2): c = -0.5. Exactly one consistent is the answer; none or several: unresolved, report the estimates.
        Added after a one-seed pilot (reported separately, not part of that rule): a function of n * p, b - c = 0.
        Model check: per cell, observed vs fitted median;
        any cell off by > 10 % means the log-linear form misfits (reported)."""
    M = ["planted_recovery", "union_f1"]
    seeds = list(range(101, 126))
    cells = [(st, n, sn) for st in NS_ST for n in NS_N for sn in NS_S]
    D = {}
    for st, n, sn in cells:
        for c in FAC_C:
            f = os.path.join(pdir, f"O_{st}_n{n}_s{sn}_{c}.csv")
            if os.path.exists(f) and os.path.getsize(f) > 0:
                D[(st, n, sn, c)] = pd.read_csv(f).set_index("seed").sort_index()
    cands = [c for c in FAC_C if all((st, n, sn, c) in D and list(D[(st, n, sn, c)].index) == seeds
                                     and D[(st, n, sn, c)][M].notna().all().all() for st, n, sn in cells)]
    for c in FAC_C:
        if c not in cands:
            miss = [k for k in cells if (*k, c) not in D or list(D[(*k, c)].index) != seeds]
            print(f"  EXCLUDED (incomplete): {c} on {miss[:6]}{' ...' if len(miss) > 6 else ''}")
    if not cands:
        return
    rows, deficit, flags, fails = [], {c: [] for c in cands}, {c: [] for c in cands}, {c: [] for c in cands}
    for st, n, sn in cells:
        row = dict(structure=st, n=int(n), s=float(sn))
        for m in M:
            best = max(cands, key=lambda c: D[(st, n, sn, c)][m].mean())
            for c in cands:
                row[f"{c}:{'rec' if m == 'planted_recovery' else 'uF1'}"] = round(D[(st, n, sn, c)][m].mean(), 3)
                mm, lo, hi = _ci(D[(st, n, sn, best)][m] - D[(st, n, sn, c)][m]) if c != best else (0.0, 0.0, 0.0)
                deficit[c].append((mm, (st, n, sn), m))
                if mm > 0.02 and lo > 0:
                    flags[c].append((st, n, sn, m, round(mm, 3), round(lo, 3), round(hi, 3)))
                if mm > 0.05 and lo > 0:
                    fails[c].append((st, n, sn, m, round(mm, 3), round(lo, 3), round(hi, 3)))
        row["best_rec"] = round(max(D[(st, n, sn, c)].planted_recovery.mean() for c in cands), 3)
        rows.append(row)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n==== per-factor mean deficit to the cell's best (recovery | union-F1), descriptive")
    for fac, idx, levels in (("structure", 0, NS_ST), ("n", 1, NS_N), ("noise s", 2, NS_S)):
        for lv in levels:
            out = []
            for c in cands:
                dr = [d for d, k, m in deficit[c] if k[idx] == lv and m == "planted_recovery"]
                du = [d for d, k, m in deficit[c] if k[idx] == lv and m == "union_f1"]
                out.append(f"{c} {np.mean(dr):.3f} | {np.mean(du):.3f}")
            print(f"  {fac:9s} {lv:5s}  " + "    ".join(out))
    print("\n==== flags (> 0.02, CI excluding 0) and failures (> 0.05, CI excluding 0): (cell, metric, mean, lo, hi)")
    for c in cands:
        w = max(deficit[c])
        print(f"  {c:9s} worst-case deficit {w[0]:.3f} {w[1]} {w[2]}; flags {len(flags[c])}: {flags[c] or 'none'}")
        print(f"  {'':9s} failures {len(fails[c])}: {fails[c] or 'none'}")
    ok = [c for c in cands if not fails[c]]
    print("\n==== reading (1), method (sec. 50.28)")
    if ok:
        pref = [c for c in ok if c in RATIO_SHARED] or ok
        win = min(pref, key=lambda c: max(deficit[c])[0])
        print(f"  H1 holds over this range: candidates without failure {ok} -> recommended {win}")
    else:
        print("  H2: every candidate fails somewhere. Failure map by factor level (cells with a failure / cells):")
        for c in cands:
            for fac, idx, levels in (("structure", 0, NS_ST), ("n", 1, NS_N), ("noise s", 2, NS_S)):
                cnt = {lv: len({f[:3] for f in fails[c] if f[idx] == lv}) for lv in levels}
                print(f"    {c:9s} {fac:9s} " + ", ".join(f"{lv}: {cnt[lv]}/{len(cells) // len(levels)}" for lv in levels))
        for st, n, sn in cells:
            good = [c for c in cands if not any(f[:3] == (st, n, sn) for f in fails[c])]
            print(f"    cell {st:4s} n {n:3s} s {sn:3s}: candidates without failure {good}")

    first = lambda s: np.array([float(str(v).split(";")[0]) for v in s if str(v) not in ("nan", "")])
    print("\n==== where the learned values land (median [10 %, 90 %]; p 1000; n 100 from sec. 50.26, seeds 76-100)")
    for c, col in (("ratio_sh", "lat_ratio"), ("scale_sh", "lat_sigma2")):
        for st in NS_ST:
            for sn in NS_S:
                out = []
                for n in ["50", "100", "200", "500"]:
                    f = (os.path.join(pdir, f"N_{st}_p1000_s{sn}_{c}.csv") if n == "100"
                         else os.path.join(pdir, f"O_{st}_n{n}_s{sn}_{c}.csv"))
                    if not os.path.exists(f) or os.path.getsize(f) == 0:
                        out.append(f"n {n}: -")
                        continue
                    v = first(pd.read_csv(f)[col])
                    out.append(f"n {n}: {np.median(v):.4f} [{np.percentile(v, 10):.4f}, {np.percentile(v, 90):.4f}]")
                print(f"  {c:9s} {col:10s} {st:4s} s {sn:3s}  " + "   ".join(out))

    print("\n==== reading (2), what the learned ratio follows: log r = a_structure + b log p + c log n")
    fits = []                                            # (cell key, structure, p, n, log ratio) per fit
    for st in NS_ST:
        for sn in NS_S:
            for n in NS_N:
                f = os.path.join(pdir, f"O_{st}_n{n}_s{sn}_ratio_sh.csv")
                if os.path.exists(f) and os.path.getsize(f) > 0:
                    fits += [((st, "1000", n, sn), st, 1000, int(n), np.log(r)) for r in first(pd.read_csv(f).lat_ratio)]
            for p in FAC_P:
                f = os.path.join(pdir, f"N_{st}_p{p}_s{sn}_ratio_sh.csv")
                if os.path.exists(f) and os.path.getsize(f) > 0:
                    fits += [((st, p, "100", sn), st, int(p), 100, np.log(r)) for r in first(pd.read_csv(f).lat_ratio)]
    keys = sorted({k for k, *_ in fits})
    by = {k: [x for x in fits if x[0] == k] for k in keys}

    def ols(sample):
        Xd = np.array([[float(st == s) for s in NS_ST] + [np.log(p), np.log(n)] for _, st, p, n, _ in sample])
        yv = np.array([lr for *_, lr in sample])
        return np.linalg.lstsq(Xd, yv, rcond=None)[0]

    beta = ols(fits)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        smp = []
        for k in keys:
            g = by[k]
            smp += [g[i] for i in rng.integers(0, len(g), len(g))]
        boot.append(ols(smp))
    boot = np.array(boot)
    b, c = beta[-2], beta[-1]
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
    cb, cc, cbc = ci(boot[:, -2]), ci(boot[:, -1]), ci(boot[:, -2] + boot[:, -1])
    print(f"  {len(fits)} fits in {len(keys)} cells")
    print(f"  b (log p) {b:+.3f} [{cb[0]:+.3f}, {cb[1]:+.3f}]   c (log n) {c:+.3f} [{cc[0]:+.3f}, {cc[1]:+.3f}]"
          f"   b + c {b + c:+.3f} [{cbc[0]:+.3f}, {cbc[1]:+.3f}]")
    near = lambda lohi, v: lohi[0] - 0.1 <= v <= lohi[1] + 0.1       # CI within 0.1 of the prediction
    hyp = {"p alone (c = 0)": near(cc, 0.0), "p / n (b + c = 0)": near(cbc, 0.0), "noise floor (c = -0.5)": near(cc, -0.5)}
    for h, v in hyp.items():
        print(f"    {h:24s} {'consistent' if v else 'excluded'}")
    held = [h for h, v in hyp.items() if v]
    print(f"  -> {held[0] if len(held) == 1 else 'unresolved (' + (', '.join(held) or 'none') + ' consistent)'}")
    cpn = ci(boot[:, -2] - boot[:, -1])                 # added after the one-seed pilot (sec. 50.28), not a priori
    print(f"  pilot-suggested, not a priori: a function of n * p (b = c): b - c {b - c:+.3f} [{cpn[0]:+.3f}, {cpn[1]:+.3f}]"
          f" -> {'consistent' if near(cpn, 0.0) else 'excluded'}")
    print("  model check, per cell: observed median ratio vs fitted (off by > 10 % = misfit)")
    mis = 0
    for k in keys:
        st, p, n, sn = k
        obs = np.exp(np.median([lr for *_, lr in by[k]]))
        fit = np.exp(beta[NS_ST.index(st)] + b * np.log(int(p)) + c * np.log(int(n)))
        off = obs / fit - 1
        mis += abs(off) > 0.10
        print(f"    {st:4s} p {p:4s} n {n:3s} s {sn:3s}  observed {obs:.4f}  fitted {fit:.4f}  {off:+.1%}{'  MISFIT' if abs(off) > 0.10 else ''}")
    print(f"  cells off by > 10 %: {mis} of {len(keys)}")


JE_SEEDS = list(range(151, 176))
JE_STRUCT = {"latent": "lat", "equicorr": "equi", "distinct": "dist"}


def djointens(pdir, *_):
    """Sec. 50.38: joint fit (F3J) vs 12 independent fits of the same model (F3Ens) under the adopted defaults, fresh
    seeds 151-175 (W_*.csv), and on real data (WR_*.csv). Readings fixed in the brief (user 2026-12-05: "go"):
    synthetic, per cell: paired union-F1 J - Ens; edge = mean >= +0.02 with the 95 % CI excluding 0, loss = mean <= -0.02
    with the CI excluding 0. Per task: HOLDS if edges in >= half of the cells and losses in <= 1; DROPPED (a stated
    boundary) if edges in < a quarter; otherwise RESTRICTED to the named edge cells.
    Real data, per dataset and D: HOLDS if solutions after clustering J - Ens >= +3 with the CI excluding 0 and the mean
    end-model F1 difference within 0.02 (|paired mean| <= 0.02)."""
    d = load(pdir, "W_*.csv")
    if len(d):
        d["cell"] = (d.generator.map(JE_STRUCT) + " n" + d.n.astype(str) + " p" + d.p.astype(str)
                     + " s" + d.y_noise.map(lambda v: f"{v:g}"))
        for task, g in d.groupby("task"):
            print(f"\n== {task}: J - Ens per cell (union-F1, planted recovery, distinct raw supports of 12); "
                  "* = 95 % CI excludes 0")
            out, edges, losses, incomplete = [], [], [], []
            for cell, gc in sorted(g.groupby("cell"), key=lambda kv: kv[0]):
                v = {m: gc.pivot_table(index="seed", columns="arm", values=m) for m in
                     ("union_f1", "planted_recovery", "n_distinct_raw")}
                if not {"F3J", "F3Ens"} <= set(v["union_f1"].columns):
                    incomplete.append(f"{cell} (one arm missing)"); continue
                pr = v["union_f1"].dropna()
                if len(pr) < len(JE_SEEDS):
                    incomplete.append(f"{cell} ({len(pr)} paired seeds)")
                if len(pr) < 2:
                    continue
                m, lo, hi = _ci(pr["F3J"] - pr["F3Ens"])
                tag = "EDGE" if (m >= 0.02 and lo > 0) else ("LOSS" if (m <= -0.02 and hi < 0) else "")
                (edges if tag == "EDGE" else losses if tag == "LOSS" else []).append(cell)
                pdiff = (v["planted_recovery"]["F3J"] - v["planted_recovery"]["F3Ens"]).dropna()
                out.append(dict(cell=cell, seeds=len(pr), uF1_J=pr["F3J"].mean(), uF1_Ens=pr["F3Ens"].mean(),
                                dF1=f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", reading=tag,
                                rec_J=v["planted_recovery"]["F3J"].mean(), rec_Ens=v["planted_recovery"]["F3Ens"].mean(),
                                dRec=short(pdiff), distinct_J=v["n_distinct_raw"]["F3J"].mean(),
                                distinct_Ens=v["n_distinct_raw"]["F3Ens"].mean()))
            print(pd.DataFrame(out).round(3).to_string(index=False))
            nc = len(out)
            if incomplete:
                print(f"  INCOMPLETE: {', '.join(incomplete)}")
            print(f"  cells {nc}: edges {len(edges)}, losses {len(losses)}")
            if len(edges) >= nc / 2 and len(losses) <= 1:
                verdict = "HOLDS"
            elif len(edges) < nc / 4:
                verdict = "DROPPED (stated boundary)"
            else:
                verdict = "RESTRICTED to the edge cells: " + ", ".join(edges)
            print(f"  -> {task}: {verdict}" + (f"; losses in: {', '.join(losses)}" if losses else ""))
    r = load(pdir, "WR_*.csv")
    if len(r):
        print("\n== real data: J - Ens per dataset and D (paired over torch seeds); * = 95 % CI excludes 0")
        for (ds, D_), g in r.groupby(["dataset", "D"]):
            v = {m: g.pivot_table(index="seed", columns="arm", values=m) for m in
                 ("nsol", "n_distinct_raw", "f1_mean", "f1_best", "f1_min")}
            if not {"F3J", "F3Ens"} <= set(v["nsol"].columns):
                print(f"  {ds} D {D_}: one arm missing"); continue
            dn = (v["nsol"]["F3J"] - v["nsol"]["F3Ens"]).dropna()
            df1 = (v["f1_mean"]["F3J"] - v["f1_mean"]["F3Ens"]).dropna()
            m, lo, hi = _ci(dn)
            f1m = df1.mean() if len(df1) else np.nan
            ok = m >= 3 and lo > 0 and abs(f1m) <= 0.02
            print(f"  {ds} D {D_} ({len(dn)} seeds): solutions J {v['nsol']['F3J'].mean():.1f} / Ens "
                  f"{v['nsol']['F3Ens'].mean():.1f}, diff {m:+.2f} [{lo:+.2f}, {hi:+.2f}]; distinct raw J "
                  f"{v['n_distinct_raw']['F3J'].mean():.1f} / Ens {v['n_distinct_raw']['F3Ens'].mean():.1f}; "
                  f"F1 mean J - Ens {short(df1)}, best {short((v['f1_best']['F3J'] - v['f1_best']['F3Ens']).dropna())}, "
                  f"worst {short((v['f1_min']['F3J'] - v['f1_min']['F3Ens']).dropna())} -> {'HOLDS' if ok else 'does not hold'}")


def _paired_cells(d, a_tag, b_tag, metric):
    """Per cell: paired (seed) difference a - b of metric; returns rows with mean, CI and the edge / loss tags."""
    out = []
    for cell, g in sorted(d.groupby("cell"), key=lambda kv: kv[0]):
        v = g.pivot_table(index="seed", columns="tag", values=metric)
        if not {a_tag, b_tag} <= set(v.columns):
            continue
        x = (v[a_tag] - v[b_tag]).dropna()
        if len(x) < 2:
            continue
        m, lo, hi = _ci(x)
        tag = ("EDGE" if (m >= 0.02 and lo > 0) else
               "FAIL" if (m <= -0.05 and hi < 0) else "FLAG" if (m <= -0.02 and hi < 0) else "")
        out.append(dict(cell=cell, seeds=len(x), a=v[a_tag].mean(), b=v[b_tag].mean(),
                        diff=f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", reading=tag))
    return pd.DataFrame(out)


def dcandidates(pdir, *_):
    """Sec. 50.55 readings (fixed before the run; COMPARISON_PLAN sec. 50.55). Classification cells of sec. 50.38 (P + Q),
    seeds 151-175, files XC_*.csv; tags mc_J (adopted default, joint), ssl1_J / ssl1_E (SSL 141.4 / 1, joint /
    independent), ssl2_J (SSL 141.4 / 2, joint). Primary metric core_union_f1.
      candidate vs default (ssl*_J - mc_J), per cell: EDGE >= +0.02, FLAG <= -0.02, FAIL <= -0.05 (each with the CI
      excluding 0). A candidate REPLACES the default if it has no FAIL cell and more EDGE than FLAG + FAIL cells; if both
      do, the one with more EDGE cells (then the smaller mean core union) is chosen.
      joint vs independent under SSL 141.4 / 1 (ssl1_J - ssl1_E): the sec. 50.38 rule (HOLDS / RESTRICTED / DROPPED).
    Secondary: the same comparisons on top-D union_f1 and on core_planted_recovery; core union sizes."""
    d = load(pdir, "XC_*.csv")
    if d.empty:
        print("no XC files"); return
    d["cell"] = (d.generator.map(JE_STRUCT) + " n" + d.n.astype(str) + " p" + d.p.astype(str)
                 + " s" + d.y_noise.map(lambda v: f"{v:g}"))
    pn = d.prior_name.fillna(d.prior)
    d["tag"] = np.where(pn == "ssl", "ssl" + d.ssl_lam1.map(lambda v: f"{v:g}"), pn) + "_" + d.arm.map({"F3J": "J", "F3Ens": "E"})
    print("runs per tag:", d.groupby("tag").size().to_dict())
    print(d.groupby("tag")[["core_union_f1", "core_precision", "core_recall", "core_union_size", "core_count_median",
                            "core_planted_recovery", "union_f1"]].mean().round(3).to_string())
    verdicts = {}
    for cand in ("ssl1_J", "ssl2_J"):
        t = _paired_cells(d, cand, "mc_J", "core_union_f1")
        if t.empty:
            continue
        e, fl, fa = (t.reading == "EDGE").sum(), (t.reading == "FLAG").sum(), (t.reading == "FAIL").sum()
        rep = fa == 0 and e > fl + fa
        verdicts[cand] = (rep, e, d[d.tag == cand].core_union_size.mean())
        print(f"\n== {cand} - mc_J, core union-F1 ({len(t)} cells): EDGE {e}, FLAG {fl}, FAIL {fa} -> "
              f"{'REPLACES' if rep else 'does not replace'} the default")
        print(t.round(3).to_string(index=False))
        for sec in ("union_f1", "core_planted_recovery"):
            t2 = _paired_cells(d, cand, "mc_J", sec)
            print(f"   secondary {sec}: EDGE {(t2.reading == 'EDGE').sum()}, FLAG {(t2.reading == 'FLAG').sum()}, "
                  f"FAIL {(t2.reading == 'FAIL').sum()} of {len(t2)}")
    ok = {k: v for k, v in verdicts.items() if v[0]}
    if ok:
        best = sorted(ok.items(), key=lambda kv: (-kv[1][1], kv[1][2]))[0][0]
        print(f"\n  -> chosen candidate: {best}")
    else:
        print("\n  -> no candidate replaces the default")
    t = _paired_cells(d, "ssl1_J", "ssl1_E", "core_union_f1")
    if not t.empty:
        n = len(t); e = (t.reading == "EDGE").sum(); lo = ((t.reading == "FLAG") | (t.reading == "FAIL")).sum()
        verdict = ("HOLDS" if (e >= n / 2 and lo <= 1) else "DROPPED (stated boundary)" if e < n / 4 else "RESTRICTED")
        print(f"\n== joint vs independent under SSL 141.4 / 1, core union-F1 ({n} cells): edges {e}, losses {lo} -> {verdict}")
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    mode = sys.argv[4] if len(sys.argv) > 4 else "pilot"
    {"pilot": pilot, "stage1": stage1, "rq1": rq1, "bench": bench, "diag": diag, "temper": temper, "baselines": baselines, "map": dmap, "confirm": dconfirm, "latent": dlatent, "decide": ddecide, "units": dunits, "ratio": dratio, "factorial": dfactorial, "nsweep": dnsweep, "cls": dcls, "clsn": dclsn, "info": dinfo, "oracle": doracle, "jointens": djointens, "candidates": dcandidates}[mode](sys.argv[1], sys.argv[2], sys.argv[3])
