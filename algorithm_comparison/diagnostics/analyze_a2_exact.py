"""Scores plan sec. 50.74 (rules fixed there). Usage: analyze_a2_exact.py <dir with A2_*.csv>
Sec. 50.76 (scarce components): analyze_a2_exact.py --scarce <dir with A2_K{2,3,4}_*.csv>
Sec. 50.79 (20 features): analyze_a2_exact.py --big <dir with A2_K*_*_s*.csv>
Sec. 50.81 (starts): analyze_a2_exact.py --starts <dirs with A2S_*.csv>
Sec. 50.83 (rule-based schedule): analyze_a2_exact.py --adaptive <dirs with A2S_*.csv, A2A_*.csv and A2A_*.json>
Sec. 50.85 (start temperature, search starts): analyze_a2_exact.py --fw <dirs with A2S_*, A2A_*, A2F_* files>
Sec. 50.87 (confirmatory run): analyze_a2_exact.py --confirm <dirs with A2S_*, A2A_*, A2F_* files>
Sec. 50.88 (early stopping per temperature): analyze_a2_exact.py --early <the same dirs, with A2FB_* counts>
Sec. 50.89 (early4 at 20 features): analyze_a2_exact.py --early20 <dirs with A2S_*, A2A_*, A2F_* files>
Sec. 50.101 (listed build-up): analyze_a2_exact.py --listed <dirs with the sec. 50.98 A2F_* files and the A2L_* files>
Sec. 50.103 (Mai et al.'s choices, 2x2x2): analyze_a2_exact.py --factorial <dirs with A2X_*, the A2F_* and A2L_* files>
Sec. 50.107 (prior expected size m, fresh seeds 21-30): analyze_a2_exact.py --sizeprior <dir with A2M_* files>"""
import glob, os, sys
import numpy as np, pandas as pd


def main():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(sys.argv[1], "A2_*.csv")))], ignore_index=True)
    print("designs", len(d), d.groupby("dataset").size().to_dict())
    cur = d.cur_copies.sum() / d.cur_live.sum(); a2 = d.a2_copies.sum() / d.a2_live.sum()
    g = d.groupby("dataset").agg(cur_tv=("cur_tv", "mean"), a2_tv=("a2_tv", "mean"))
    ok = {"1_precondition": cur >= 0.20, "2_a2_copies": a2 <= 0.05, "3_group_distance": bool((g.a2_tv < g.cur_tv).all())}
    print(f"(1) current-family copies: {d.cur_copies.sum()} of {d.cur_live.sum()} live = {cur:.1%} (>= 20 %) -> "
          f"{'met' if ok['1_precondition'] else 'NOT MET (inconclusive)'}")
    print(f"(2) A2 copies: {d.a2_copies.sum()} of {d.a2_live.sum()} live = {a2:.1%} (<= 5 %) -> "
          f"{'pass' if ok['2_a2_copies'] else 'FAIL'}")
    print("(3) group distance (mean over seeds):")
    print(g.round(4).to_string())
    print(f"    A2 below current in both datasets -> {'pass' if ok['3_group_distance'] else 'FAIL'}")
    verdict = ("INCONCLUSIVE" if not ok["1_precondition"] else
               "PASS" if ok["2_a2_copies"] and ok["3_group_distance"] else "FAIL")
    print("VERDICT", verdict)
    # diagnostics (not rules)
    pd.set_option("display.width", 250)
    diag = d.groupby("dataset").agg(cur_kl=("cur_kl", "mean"), cur_kl_gamma=("cur_kl_gamma", "mean"),
                                    a2_kl=("a2_kl", "mean"), cur_live=("cur_live", "mean"),
                                    cur_distinct=("cur_distinct", "mean"), a2_live=("a2_live", "mean"),
                                    a2_distinct=("a2_distinct", "mean"), exact_n90=("exact_n90", "median"),
                                    sec_a2=("sec_a2", "median"))
    print("\ndiagnostics (means; n90 and seconds medians):")
    print(diag.round(3).to_string())
    print(f"\nA2 KL <= current KL in gamma (optimiser check): {(d.a2_kl <= d.cur_kl_gamma + 1e-9).mean():.0%}; "
          f"current KL in gamma <= full KL + 3 s.e.: {(d.cur_kl_gamma <= d.cur_kl + 3 * d.cur_kl_se).mean():.0%}")
    print("A2 best start:", d.a2_start.str.replace(r"\d+$", "", regex=True).value_counts().to_dict())
    print("\nper design:")
    cols = ["dataset", "seed", "group_rmax", "planted_pip", "exact_n90", "cur_live", "cur_copies", "cur_tv", "cur_kl",
            "cur_kl_gamma", "a2_live", "a2_copies", "a2_tv", "a2_kl"]
    print(d[cols].round(3).to_string(index=False))
    print("\ncomponents (weight: support, columns are the 15 local features, groups 0-2, 3-5, ...):")
    for r in d.itertuples():
        print(f"  {r.dataset} {r.seed}\n    current: {r.cur_comps}\n    A2:      {r.a2_comps}")


def scarce(path):
    """Sec. 50.76: K = 2, 3, 4; rule 1 on designs with >= K exact feature sets of probability >= 0.05."""
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(path, "A2_K*_*.csv")))], ignore_index=True)
    print("fits", len(d), d.groupby(["K", "dataset"]).size().to_dict())
    ok, rows = {}, []
    for K, g in d.groupby("K"):
        s = g[g.exact_n05 >= K]
        sh = s.a2_copies.sum() / s.a2_live.sum()
        tv = g.groupby("dataset").agg(cur_tv=("cur_tv", "mean"), a2_tv=("a2_tv", "mean"))
        ok[f"K{K}_copies"] = sh <= 0.05
        ok[f"K{K}_group_distance"] = bool((tv.a2_tv < tv.cur_tv).all())
        print(f"\nK {K}: scored designs {len(s)}")
        print(f"  (1) A2 copies {s.a2_copies.sum()} of {s.a2_live.sum()} live = {sh:.1%} (<= 5 %) -> "
              f"{'pass' if ok[f'K{K}_copies'] else 'FAIL'}   [current family: {s.cur_copies.sum()} of {s.cur_live.sum()}]")
        print("  (2) group distance:", "; ".join(f"{i} current {r.cur_tv:.4f} vs A2 {r.a2_tv:.4f}" for i, r in tv.iterrows()),
              f"-> {'pass' if ok[f'K{K}_group_distance'] else 'FAIL'}")
        rows.append(dict(K=K, scored=len(s), a2_mass=s.a2_mass.mean(), cur_mass=s.cur_mass.mean(),
                         topK_mass=s.topK_mass.mean(), a2_mass_share=(s.a2_mass / s.topK_mass).mean(),
                         cur_mass_share=(s.cur_mass / s.topK_mass).mean(),
                         a2_copies_all=f"{g.a2_copies.sum()}/{g.a2_live.sum()}",
                         cur_copies_all=f"{g.cur_copies.sum()}/{g.cur_live.sum()}",
                         a2_kl=g.a2_kl.mean(), cur_kl=g.cur_kl.mean(), cur_kl_gamma=g.cur_kl_gamma.mean()))
    print("\nSUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})
    print("VERDICT", "PASS" if all(ok.values()) else "FAIL")
    pd.set_option("display.width", 250)
    print("\ndiagnostics (scored designs for the probabilities; all designs for copies and KL):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"\nA2 KL <= current KL in gamma (optimiser check): {(d.a2_kl <= d.cur_kl_gamma + 1e-9).mean():.0%}")
    print("A2 best start:", d.a2_start.str.replace(r"\d+$", "", regex=True).value_counts().to_dict())
    print("\ncomponents in scored designs with an A2 copy (weight: support):")
    for r in d[(d.a2_copies > 0) & (d.exact_n05 >= d.K)].itertuples():
        print(f"  K {r.K} {r.dataset} {r.seed} (sets >= 0.05: {r.exact_n05})\n    current: {r.cur_comps}\n    A2:      {r.a2_comps}")


def big(path):
    """Sec. 50.79: 20 features (groups of 4), K = 2, 3, 4, 6, 12. Rules per K as sec. 50.76 (copies <= 5 % in designs with
    >= K exact sets of probability >= 0.05; group distance A2 < current in both datasets); K 2, 3, 4 scored; K 6 only if
    >= 5 designs qualify; K 12 reported without a rule. PASS if every scored K passes both."""
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(path, "A2_K*_*.csv")))], ignore_index=True)
    print("fits", len(d), d.groupby(["K", "dataset"]).size().to_dict(), "| group size", d.gsize.unique(),
          "| starts", d.n_starts.unique())
    ok, rows = {}, []
    for K, g in d.groupby("K"):
        s = g[g.exact_n05 >= K]
        sh = s.a2_copies.sum() / max(s.a2_live.sum(), 1)
        tv = g.groupby("dataset").agg(cur_tv=("cur_tv", "mean"), a2_tv=("a2_tv", "mean"))
        scored = K in (2, 3, 4) or (K == 6 and len(s) >= 5)
        c1, c2 = sh <= 0.05, bool((tv.a2_tv < tv.cur_tv).all() and len(tv) == 2)
        if scored:
            ok[f"K{K}_copies"], ok[f"K{K}_group_distance"] = c1, c2
        tag = "" if scored else "  [not scored]"
        print(f"\nK {K}: designs {len(g)}, qualifying {len(s)}{tag}")
        print(f"  (1) A2 copies {s.a2_copies.sum()} of {s.a2_live.sum()} live = {sh:.1%} (<= 5 %) -> {'pass' if c1 else 'FAIL'}"
              f"   [current: {s.cur_copies.sum()} of {s.cur_live.sum()}; all designs A2 {g.a2_copies.sum()}/{g.a2_live.sum()},"
              f" current {g.cur_copies.sum()}/{g.cur_live.sum()}]")
        print("  (2) group distance:", "; ".join(f"{i} current {r.cur_tv:.4f} vs A2 {r.a2_tv:.4f}" for i, r in tv.iterrows()),
              f"-> {'pass' if c2 else 'FAIL'}")
        rows.append(dict(K=K, qualifying=len(s), a2_mass_share=(s.a2_mass / s.topK_mass).mean() if len(s) else np.nan,
                         cur_mass_share=(s.cur_mass / s.topK_mass).mean() if len(s) else np.nan,
                         a2_kl=g.a2_kl.mean(), cur_kl=g.cur_kl.mean(), cur_kl_gamma=g.cur_kl_gamma.mean(),
                         gap_random=(g.a2_best_random - g.a2_kl).mean(), gap_random_max=(g.a2_best_random - g.a2_kl).max(),
                         random_within_002=((g.a2_best_random - g.a2_kl) <= 0.02).mean(),
                         gap_current=(g.a2_best_current - g.a2_kl).mean(), gap_posterior=(g.a2_best_posterior - g.a2_kl).mean(),
                         sec_a2=g.sec_a2.median()))
    print("\nSUMMARY", {k: ("pass" if v else "FAIL") for k, v in ok.items()})
    print("VERDICT", "PASS" if ok and all(ok.values()) else "FAIL")
    pd.set_option("display.width", 250)
    print("\ndiagnostics (gap_* = best KL from that kind of start minus the best overall, nats):")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("\ncomponents in qualifying designs with an A2 copy (weight: support):")
    for r in d[(d.a2_copies > 0) & (d.exact_n05 >= d.K)].itertuples():
        print(f"  K {r.K} {r.dataset} {r.seed} (sets >= 0.05: {r.exact_n05})\n    current: {r.cur_comps}\n    A2:      {r.a2_comps}")


ARMS = ("random", "tempered", "indep", "search", "current", "posterior")


def starts(paths):
    """Sec. 50.81 (rules fixed there), for tempered and search separately: (1) best KL within 0.02 nats of the overall
    best (lowest over the six kinds) in >= 80 % of fits; per design size and K: (2) copies <= 5 % of live components in
    designs with >= K exact sets of probability >= 0.05, (3) group distance below the current family's in both
    datasets. PASS if all hold."""
    d = pd.concat([pd.read_csv(f) for p in paths for f in sorted(glob.glob(os.path.join(p, "A2S_*.csv")))],
                  ignore_index=True)
    print("fits", len(d), d.groupby(["gsize", "K"]).size().to_dict())
    best = d[[f"{a}_kl" for a in ARMS]].min(axis=1)
    pd.set_option("display.width", 250)
    verdict = {}
    for a in ARMS:
        gap = d[f"{a}_kl"] - best
        w002 = float((gap <= 0.02).mean())
        r1 = w002 >= 0.80
        cells = []
        for (gs, K), g in d.groupby(["gsize", "K"]):
            s = g[g.exact_n05 >= K]
            sh = s[f"{a}_copies"].sum() / max(s[f"{a}_live"].sum(), 1)
            tv = g.groupby("dataset").agg(cur=("cur_tv", "mean"), arm=(f"{a}_tv", "mean"))
            c3 = bool((tv.arm < tv.cur).all() and len(tv) == 2)
            cells.append(dict(features=5 * gs, K=K, qualifying=len(s), copies=f"{s[f'{a}_copies'].sum()}/{s[f'{a}_live'].sum()}",
                              copy_share=sh, r2=sh <= 0.05, tv_cur=";".join(f"{v:.4f}" for v in tv.cur),
                              tv_arm=";".join(f"{v:.4f}" for v in tv.arm), r3=c3,
                              within002=float((gap[g.index] <= 0.02).mean()), mean_gap=float(gap[g.index].mean()),
                              dup=float(g[f"{a}_dup"].mean()), mass_share=float((s[f"{a}_mass"] / s.topK_mass).mean())
                              if len(s) else np.nan))
        c = pd.DataFrame(cells)
        ok = r1 and bool(c.r2.all()) and bool(c.r3.all())
        tag = "" if a in ("tempered", "search") else "  [diagnostic, no rule]"
        print(f"\n== {a}{tag}: within 0.02 nats of the best in {w002:.0%} of fits (>= 80 %) -> {'pass' if r1 else 'FAIL'}; "
              f"mean gap {gap.mean():.4f}; median seconds {d[f'{a}_sec'].median():.0f}")
        print(c.round(4).to_string(index=False))
        print(f"   rules 2-3 in every cell -> {'pass' if c.r2.all() and c.r3.all() else 'FAIL'}; overall -> {'PASS' if ok else 'FAIL'}")
        if a in ("tempered", "search"):
            verdict[a] = ok
    print("\nVERDICT", {k: ("PASS" if v else "FAIL") for k, v in verdict.items()})
    print("\nbest kind of start per fit:", d[[f"{a}_kl" for a in ARMS]].idxmin(axis=1).str.replace("_kl", "").value_counts().to_dict())
    print("\nsubstitute gaps at the most probable set (median over designs; nats; path = cheaper of both/neither for "
          "substitutes within 3 nats of a swap):")
    print(d.groupby("gsize")[["gap_both_med", "gap_neither_med", "gap_path_med", "gap_n_alt"]].median().round(2).to_string())
    print("\nduplicated components before merging (mean share of K): tempered "
          f"{d.tempered_dup.mean():.2f}, independent {d.indep_dup.mean():.2f}, random {d.random_dup.mean():.2f}")


NEW, FINE = ("whole", "lik"), ("whole_fine", "lik_fine")


def _sets(comps):
    out = {}
    for c in str(comps).split(";"):
        if ":" in c:
            w, s = c.split(":"); out[s] = out.get(s, 0.0) + float(w)
    return out


def _both(comps, gs):
    """Weight on live sets holding two members of one group (groups = consecutive blocks of gs features)."""
    tot = 0.0
    for s, w in _sets(comps).items():
        g = [int(x) // gs for x in s.split("-")] if s else []
        tot += w if len(g) != len(set(g)) else 0.0
    return tot


def adaptive(paths):
    """Sec. 50.83 (rules fixed there), for whole and lik separately: (1) best KL within 0.02 nats of the overall best
    (lowest over the six kinds of sec. 50.81 and the two new arms) in >= 80 % of fits; (3) per design size and K: group
    distance below the current family's in both datasets. PASS if both hold. Copies (rule 2) reported, no gate."""
    import json
    files = lambda pat: [f for p in paths for f in sorted(glob.glob(os.path.join(p, pat)))]
    old = pd.concat([pd.read_csv(f) for f in files("A2S_*.csv")], ignore_index=True)
    key = ["dataset", "seed", "gsize", "K"]
    new = pd.concat([pd.read_csv(f) for f in files("A2A_*.csv")], ignore_index=True)
    new = new.groupby(key, as_index=False).first()                     # one arm per file on RCI: combine per fit
    d = new.merge(old[key + ["cur_tv"] + [f"{a}_{c}" for a in ARMS for c in ("kl", "comps")]], on=key, how="left",
                  validate="1:1")
    print("fits", len(d), d.groupby(["gsize", "K"]).size().to_dict(), "| without a sec. 50.81 row:",
          int(d.cur_tv.isna().sum()))
    allk = [f"{a}_kl" for a in ARMS + NEW]
    best = d[allk].min(axis=1)
    win = d[allk].idxmin(axis=1).str[:-3]
    best_comps = pd.Series([d.at[i, f"{w}_comps"] for i, w in win.items()], index=d.index)
    tr = {}
    for f in files("A2A_*.json"):
        b = os.path.basename(f)[:-5].split("_")                          # A2A_g<gs>_K<K>_<dataset>[_s<seed>]
        for s, arms in json.load(open(f)).items():
            tr.setdefault((b[3], int(s), int(b[1][1:]), int(b[2][1:])), {}).update(arms)
    pd.set_option("display.width", 250)
    verdict = {}
    for a in NEW + FINE:
        if f"{a}_kl" not in d:
            continue
        sub = d[d[f"{a}_kl"].notna()]
        gap = sub[f"{a}_kl"] - best[sub.index]
        w002 = float((gap <= 0.02).mean()); r1 = w002 >= 0.80
        cells = []
        for (gs, K), g in sub.groupby(["gsize", "K"]):
            s = g[g.exact_n05 >= K]
            tv = g.groupby("dataset").agg(cur=("cur_tv", "mean"), arm=(f"{a}_tv", "mean"))
            stg = np.concatenate([np.array(str(x).split(";"), int) for x in g[f"{a}_stages"]])
            cells.append(dict(features=5 * gs, K=K, within002=float((gap[g.index] <= 0.02).mean()),
                              mean_gap=float(gap[g.index].mean()), tv_cur=";".join(f"{v:.4f}" for v in tv.cur),
                              tv_arm=";".join(f"{v:.4f}" for v in tv.arm),
                              r3=bool((tv.arm < tv.cur).all() and len(tv) == 2),
                              copies=f"{s[f'{a}_copies'].sum()}/{s[f'{a}_live'].sum()}",
                              copy_share=s[f"{a}_copies"].sum() / max(s[f"{a}_live"].sum(), 1),
                              stages_med=float(np.median(stg)), stages_max=int(stg.max()),
                              capped=int(g[f"{a}_capped"].sum()), both=float(g[f"{a}_both"].mean()),
                              sec_med=float(g[f"{a}_sec"].median())))
        c = pd.DataFrame(cells)
        ok = r1 and bool(c.r3.all())
        tag = "" if a in NEW else "  [diagnostic, 0.01 nats per stage; no rule]"
        print(f"\n== {a}{tag}: within 0.02 nats of the best in {w002:.0%} of {len(sub)} fits (>= 80 %) -> "
              f"{'pass' if r1 else 'FAIL'}; mean gap {gap.mean():.4f}")
        print(c.round(4).to_string(index=False))
        print(f"   rule 3 in every cell -> {'pass' if c.r3.all() else 'FAIL'}; overall -> {'PASS' if ok else 'FAIL'}"
              f"   (copies = rule 2, monitored: {c.copy_share.gt(0.05).sum()} cells above 5 %)")
        if a in NEW:
            verdict[a] = ok
        miss = gap > 0.02
        if miss.any():
            lt = np.array([len(_sets(x)) for x in sub[f"{a}_comps"]]); lb = np.array([len(_sets(x)) for x in best_comps[sub.index]])
            bt = np.array([_both(x, gs) for x, gs in zip(sub[f"{a}_comps"], sub.gsize)])
            bb = np.array([_both(x, gs) for x, gs in zip(best_comps[sub.index], sub.gsize)])
            m = miss.values
            print(f"   misses {m.sum()}: gap median {gap[miss].median():.3f}, max {gap[miss].max():.3f}; fewer live sets "
                  f"than the best {int((lt < lb)[m].sum())}; weight on 'both' sets {bt[m].mean():.2f} (best {bb[m].mean():.2f})")
        rows = []
        for i in sub.index:
            k = (d.at[i, "dataset"], int(d.at[i, "seed"]), int(d.at[i, "gsize"]), int(d.at[i, "K"]))
            if k not in tr or a not in tr[k]:
                continue
            ks = [float(x) for x in str(d.at[i, f"{a}_kl_starts"]).split(";")]
            tj = tr[k][a][int(np.argmin(ks))]
            mid = min(tj, key=lambda r: abs(r["t"] - 0.5))
            rows.append(dict(miss=bool(gap[i] > 0.02), d0=tj[0]["distinct"], dmid=mid["distinct"], d1=tj[-1]["distinct"],
                             b0=tj[0]["both"], bmid=mid["both"], b1=tj[-1]["both"]))
        if rows:
            print("   best start's path (mean): distinct live sets at t 0.1 / ~0.5 / 1 and weight on 'both' sets")
            print(pd.DataFrame(rows).groupby("miss").mean().round(2).to_string())
    print("\nVERDICT", {k: ("PASS" if v else "FAIL") for k, v in verdict.items()})
    hand = d.tempered_kl - best
    print(f"\nhand schedule (sec. 50.81) against the same best: within 0.02 nats in {(hand <= 0.02).mean():.0%}")
    print("best kind of start per fit:", win.value_counts().to_dict())


FW = ("t003", "t03", "build", "repair")


def fw(paths):
    """Sec. 50.85 (rule fixed there), each new arm separately: best KL within 0.02 nats of the overall best (lowest over
    the six kinds of sec. 50.81, whole and lik of sec. 50.83, and the four new arms) in >= 90 % of the 60 fits -> goes to
    the confirmatory run. Copies and group distance reported. Diagnostics: single starts, misses, search accuracy."""
    import json
    files = lambda pat: [f for p in paths for f in sorted(glob.glob(os.path.join(p, pat)))]
    key = ["dataset", "seed", "gsize", "K"]
    read = lambda pat: pd.concat([pd.read_csv(f) for f in files(pat)], ignore_index=True)
    d = read("A2F_*.csv")
    old = read("A2S_*.csv"); ad = read("A2A_*.csv").groupby(key, as_index=False).first()
    cols = lambda arms: [f"{a}_{c}" for a in arms for c in ("kl", "kl_starts", "comps", "tv", "copies", "live", "sec")]
    d = d.merge(old[key + ["cur_tv"] + cols(ARMS)], on=key, how="left", validate="1:1")
    d = d.merge(ad[key + cols(NEW)], on=key, how="left", validate="1:1")
    print("fits", len(d), d.groupby(["gsize", "K"]).size().to_dict(), "| without earlier rows:",
          int(d.cur_tv.isna().sum() + d.whole_kl.isna().sum()))
    print("tempered fits before repair = sec. 50.83 whole arm:",
          f"{int((d.repair_kl_before == d.whole_kl_starts).sum())} of {len(d)}")
    allk = [f"{a}_kl" for a in ARMS + NEW + FW]
    best = d[allk].min(axis=1); win = d[allk].idxmin(axis=1).str[:-3]
    best_comps = [d.at[i, f"{w}_comps"] for i, w in win.items()]
    pd.set_option("display.width", 250)
    hit, rows, verdict = {}, [], {}
    for a in FW + NEW + ARMS:
        gap = d[f"{a}_kl"] - best
        hit[a] = gap <= 0.02
        one = np.concatenate([np.array(str(x).split(";"), float) - b for x, b in zip(d[f"{a}_kl_starts"], best)])
        rows.append(dict(arm=a, hits=int(hit[a].sum()), share=float(hit[a].mean()), mean_gap=float(gap.mean()),
                         one_start=float((one <= 0.02).mean()), sec_med=float(d[f"{a}_sec"].median()),
                         sec_sum=float(d[f"{a}_sec"].sum())))
        if a in FW:
            verdict[a] = hit[a].mean() >= 0.90
    print("\nall arms against the same best (one_start: share of single starts within 0.02 nats):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for a in FW:
        gap = d[f"{a}_kl"] - best
        cells = []
        for (gs, K), g in d.groupby(["gsize", "K"]):
            s = g[g.exact_n05 >= K]
            tv = g.groupby("dataset").agg(cur=("cur_tv", "mean"), arm=(f"{a}_tv", "mean"), wh=("whole_tv", "mean"))
            cells.append(dict(features=5 * gs, K=K, within002=float(hit[a][g.index].mean()),
                              whole002=float(hit["whole"][g.index].mean()), mean_gap=float(gap[g.index].mean()),
                              tv_cur=";".join(f"{v:.4f}" for v in tv.cur), tv_whole=";".join(f"{v:.4f}" for v in tv.wh),
                              tv_arm=";".join(f"{v:.4f}" for v in tv.arm),
                              copies=f"{s[f'{a}_copies'].sum()}/{s[f'{a}_live'].sum()}", sec_med=float(g[f"{a}_sec"].median())))
        print(f"\n== {a}: within 0.02 nats of the best in {hit[a].mean():.0%} of {len(d)} fits (>= 90 %) -> "
              f"{'GOES TO THE CONFIRMATORY RUN' if verdict[a] else 'no'}")
        print(pd.DataFrame(cells).round(4).to_string(index=False))
        m = (~hit[a]).values
        if m.any():
            lt = np.array([len(_sets(x)) for x in d[f"{a}_comps"]]); lb = np.array([len(_sets(x)) for x in best_comps])
            lack = np.array([bool(set(_sets(b)) - set(_sets(x))) for x, b in zip(d[f"{a}_comps"], best_comps)])
            bt = np.array([_both(x, gs) for x, gs in zip(d[f"{a}_comps"], d.gsize)])
            print(f"   misses {m.sum()}: gap median {gap[m].median():.3f}, max {gap[m].max():.3f}; lacks a set of the best "
                  f"{int(lack[m].sum())}; fewer live sets {int((lt < lb)[m].sum())}; weight on 'both' sets {bt[m].mean():.2f}")
            print("   ", "; ".join(f"{d.at[i, 'dataset'][0]}{d.at[i, 'seed']}/K{d.at[i, 'K']} {gap[i]:.3f} ({win[i]})"
                                    for i in d.index[m]))
    steps, rep = {"build": [], "repair": []}, []
    for f in files("A2F_*.json"):
        for s, arms in json.load(open(f)).items():
            for a in steps:
                for r in arms.get(a, []):
                    steps[a] += [x for x in r["steps"] if "exact" in x]
                    if a == "repair":
                        rep.append(sum(x["kept"] for x in r["steps"]))
    for a, x in steps.items():
        if x:
            x = pd.DataFrame(x)
            print(f"\nsearch in {a}: {len(x)} searches; exact best set found {x.exact.mean():.1%}; gain found / best "
                  f"{(x.gain / x.gain_max.clip(lower=1e-300)).mean():.3f}; sets scored median {x.scored.median():.0f}; "
                  f"posterior probability of the chosen set median {x.p.median():.3f}"
                  + (f"; moves kept {x.kept.mean():.0%}" if a == "repair" else ""))
    if rep:
        print("repair: kept moves per start", pd.Series(rep).value_counts().sort_index().to_dict(), "| fits gained over the "
              f"tempered fit {int((hit['repair'] & ~hit['whole']).sum())}, lost {int((~hit['repair'] & hit['whole']).sum())}")
    print("\nunions: " + "; ".join(f"{' + '.join(c)} {int(np.logical_or.reduce([hit[a] for a in c]).sum())}" for c in
          (("whole", "search"), ("build", "whole"), ("build", "search"), ("repair", "build"), ("t003", "whole", "t03"), FW)))
    print("best kind of start per fit:", win.value_counts().to_dict())
    print("\nVERDICT", {k: ("confirmatory run" if v else "no") for k, v in verdict.items()})


def _join(f_, arms):
    """One row per fit: joins the parts of each arm when its starts were split over jobs (lowest KL read out)."""
    key = ["dataset", "seed", "gsize", "K"]
    out = None
    for a in arms:                                             # join the parts of a fit (starts split over jobs)
        if f"{a}_kl" not in f_:
            continue
        x = f_[f_[f"{a}_kl"].notna()].copy()
        x["starts"] = x.starts.fillna("0;1;2;3;4").astype(str) if "starts" in x else "0;1;2;3;4"
        rows = []
        for k, g in x.groupby(key):
            r = g.loc[g[f"{a}_kl"].idxmin(), [c for c in x if c.startswith(a + "_")]].to_dict()
            for c in (f"{a}_kl_starts", f"{a}_kl_before"):
                if c in g:
                    v = {}
                    for st, z in zip(g.starts, g[c].astype(str)):
                        assert len(st.split(";")) == len(z.split(";")) and not set(st.split(";")) & set(v), (k, a)
                        v.update(zip(st.split(";"), z.split(";")))
                    assert sorted(v) == list("01234"), (k, a, sorted(v))
                    r[c] = ";".join(v[i] for i in "01234")
            r[f"{a}_sec"] = g[f"{a}_sec"].sum()
            rows.append(dict(zip(key, k), exact_n05=g.exact_n05.iloc[0], **r))
        y = pd.DataFrame(rows)
        out = y if out is None else out.merge(y.drop(columns="exact_n05"), on=key, how="outer", validate="1:1")
    return out


def confirm(paths):
    """Sec. 50.87 (rules fixed there), for repair and brep separately. Gate: (1) on the 60 fits at 20 features, best KL
    within 0.02 nats of the overall best in >= 48; (3) group distance below the current family's in both datasets, in
    every (features, K) cell. Reported line: >= 54 of the 60. Copies reported. The 15-feature fits are scored apart."""
    import json
    files = lambda pat: [f for p in paths for f in sorted(glob.glob(os.path.join(p, pat)))]
    key = ["dataset", "seed", "gsize", "K"]
    read = lambda pat: pd.concat([pd.read_csv(f) for f in files(pat)], ignore_index=True)
    f_ = read("A2F_*.csv")
    out = _join(f_, FW + ("brep",))
    old = read("A2S_*.csv"); ad = read("A2A_*.csv").groupby(key, as_index=False).first()
    cols = lambda arms: [f"{a}_{c}" for a in arms for c in ("kl", "kl_starts", "comps", "tv", "copies", "live", "sec")]
    d = out.merge(old[key + ["cur_tv"] + cols(ARMS)], on=key, how="left", validate="1:1")
    d = d.merge(ad[key + cols(NEW)], on=key, how="left", validate="1:1")
    d["exact_n05"] = d[key].merge(old[key + ["exact_n05"]], on=key, how="left").exact_n05.values  # absent in the 20-feature A2F files
    print("fits", d.groupby(["gsize", "K"]).size().to_dict())
    same = lambda a, b: f"{int((d[a] == d[b]).sum())} of {int((d[a].notna() & d[b].notna()).sum())}"
    print("before repair = sec. 50.83 whole:", same("repair_kl_before", "whole_kl_starts"),
          "| brep before repair = sec. 50.85 build:", same("brep_kl_before", "build_kl_starts"))
    arms = [a for a in FW + ("brep",) + NEW + ARMS if f"{a}_kl" in d]
    best = d[[f"{a}_kl" for a in arms]].min(axis=1); win = d[[f"{a}_kl" for a in arms]].idxmin(axis=1).str[:-3]
    bc = pd.Series([d.at[i, f"{w}_comps"] for i, w in win.items()], index=d.index)
    before = d[[f"{a}_kl" for a in NEW + ARMS]].min(axis=1)
    pd.set_option("display.width", 250)
    ok1, ok3, n54 = {}, {a: True for a in ("repair", "brep")}, {}
    for gs, g in d.groupby("gsize"):
        rows = []
        for a in arms:
            x = g[g[f"{a}_kl"].notna()]
            if not len(x):
                continue
            gap = x[f"{a}_kl"] - best[x.index]
            one = np.array([[float(v) - b for v in str(t).split(";")] for t, b in zip(x[f"{a}_kl_starts"], best[x.index])])
            rows.append(dict(arm=a, n=len(x), hits=int((gap <= 0.02).sum()), share=float((gap <= 0.02).mean()),
                             mean_gap=float(gap.mean()), one_start=float((one <= 0.02).mean()),
                             sec_mean=float(x[f"{a}_sec"].mean()), sec_med=float(x[f"{a}_sec"].median())))
            if gs == 4 and a in ok3:
                h = int((gap <= 0.02).sum()); ok1[a] = len(x) == 60 and h >= 48; n54[a] = h
        print(f"\n==== {5 * gs} features ({len(g)} fits); best lowered by the new arms by > 0.02 nats in "
              f"{int((before[g.index] - best[g.index] > 0.02).sum())} fits")
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        for a in ok3:
            x = g[g[f"{a}_kl"].notna()]
            if not len(x):
                continue
            cells = []
            for K, c in x.groupby("K"):
                s = c[c.exact_n05 >= K]
                tv = c.groupby("dataset").agg(cur=("cur_tv", "mean"), whole=("whole_tv", "mean"), arm=(f"{a}_tv", "mean"))
                r3 = bool((tv.arm < tv.cur).all() and len(tv) == 2); ok3[a] &= r3
                cells.append(dict(K=K, hits=f"{int((c[f'{a}_kl'] - best[c.index] <= 0.02).sum())}/{len(c)}",
                                  whole=f"{int((c.whole_kl - best[c.index] <= 0.02).sum())}/{len(c)}",
                                  tv_cur=";".join(f"{v:.4f}" for v in tv.cur), tv_whole=";".join(f"{v:.4f}" for v in tv.whole),
                                  tv_arm=";".join(f"{v:.4f}" for v in tv.arm), r3=r3,
                                  copies=f"{s[f'{a}_copies'].sum():.0f}/{s[f'{a}_live'].sum():.0f}",
                                  sec_med=c[f"{a}_sec"].median(), sec_max=c[f"{a}_sec"].max()))
            hit, wh = x[f"{a}_kl"] - best[x.index] <= 0.02, x.whole_kl - best[x.index] <= 0.02
            print(f"\n  {a}: against whole, fits gained {int((hit & ~wh).sum())}, lost {int((wh & ~hit).sum())}")
            print(pd.DataFrame(cells).round(4).to_string(index=False))
            for i in x.index[~hit]:
                lack = set(_sets(bc[i])) - set(_sets(d.at[i, f"{a}_comps"]))
                print(f"    miss {d.at[i, 'dataset']} {d.at[i, 'seed']} K {d.at[i, 'K']}: gap {d.at[i, f'{a}_kl'] - best[i]:.3f}"
                      f" (best from {win[i]}); sets lacking {len(lack)}; live sets {len(_sets(d.at[i, f'{a}_comps']))}"
                      f" vs {len(_sets(bc[i]))}")
    st = {}
    for f in files("A2F_*.json"):
        gs = int(os.path.basename(f).split("_")[1][1:])
        for s, ar in json.load(open(f)).items():
            for a in ok3:
                for r in ar.get(a, []):
                    st.setdefault((5 * gs, a), []).extend(dict(x, n=len(r["steps"])) for x in r["steps"])
    for k, v in sorted(st.items()):
        v = pd.DataFrame(v); m = v[v.kept]
        print(f"\nrepair step, {k[0]} features, {k[1]}: {len(v)} searches; exact best set found {v.exact.mean():.1%}; moves kept "
              f"{v.kept.mean():.0%}, of them moving a component of weight < 0.01 {(m.moved_weight < 0.01).mean():.0%}; "
              f"sets scored median {v.scored.median():.0f}")
    print("\nRULES (1: >= 48 of 60 at 20 features; 3: group distance in every cell):",
          {a: dict(rule1=ok1.get(a), hits20=n54.get(a), rule3=ok3[a], stricter_54=n54.get(a, 0) >= 54) for a in ok3})
    print("VERDICT", {a: ("PASS" if ok1.get(a) and ok3[a] else "FAIL") for a in ok3})


def early(paths, gsize=3, need=56):
    """Sec. 50.88 (rules fixed there), for early3 and early4 separately: within 0.02 nats of the overall best in >= 56 of
    the 60 fits at 15 features, and at most 1/3 of the objective evaluations of the exact version (tempering + repair,
    on the fits where the exact version was counted: files A2FB_*)."""
    import json
    files = lambda pat: [f for p in paths for f in sorted(glob.glob(os.path.join(p, pat)))]
    key = ["dataset", "seed", "gsize", "K"]
    f_ = pd.concat([pd.read_csv(f) for f in files("A2F_*.csv") + files("A2S_*.csv") + files("A2A_*.csv")], ignore_index=True)
    d = f_[f_.gsize == gsize].groupby(key, as_index=False).first()       # every arm's columns in one row per fit
    arms = [a for a in ("early3", "early4", "repair", "brep", "build", "t003", "t03") + NEW + ARMS if f"{a}_kl" in d]
    best = d[[f"{a}_kl" for a in arms]].min(axis=1)
    hit = {a: d[f"{a}_kl"] - best <= 0.02 for a in arms}
    ev, base = {}, {}
    for pat, out in (("A2F_*.json", ev), ("A2FB_*.json", base)):
        for f in files(pat):
            b = os.path.basename(f)[:-5].split("_")                      # A2F[B]_g<gs>_K<K>_<dataset>...
            if b[1] != f"g{gsize}":
                continue
            for s, ar in json.load(open(f)).items():
                for a, rs in ar.items():
                    for r in rs:
                        if "ev_temper" in r:
                            out[(a, b[3], int(s), int(b[2][1:]), r["start"])] = (r["ev_temper"], r["ev_repair"], r["sec"], r["stages"])
    print("fits", len(d), d.groupby("K").size().to_dict(), "| starts counted for the exact version", len(base))
    rows, verdict = [], {}
    for a in ("early3", "early4", "repair", "whole", "brep", "build"):
        one = np.array([[float(v) - b for v in str(x).split(";")] for x, b in zip(d[f"{a}_kl_starts"], best)]) <= 0.02
        gap = d[f"{a}_kl"] - best
        r = dict(arm=a, hits=int(hit[a].sum()), one_start=float(one.mean()), mean_gap=float(gap.mean()),
                 **{f"K{K}": int(hit[a][g.index].sum()) for K, g in d.groupby("K")},
                 tv=float(d[f"{a}_tv"].mean()), sec_mean=float(d[f"{a}_sec"].mean()))
        if f"{a}_kl_before" in d:
            bf = np.array([[float(v) - b for v in str(x).split(";")] for x, b in zip(d[f"{a}_kl_before"], best)])
            r["hits_before_repair"] = int((bf.min(1) <= 0.02).sum())
        rows.append(r)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    for a in ("early3", "early4"):
        ks = [k for k in base if (a,) + k[1:] in ev]
        B, E = np.array([base[k] for k in ks], float), np.array([ev[(a,) + k[1:]] for k in ks], float)
        ratio = (E[:, 0] + E[:, 1]).sum() / (B[:, 0] + B[:, 1]).sum()
        verdict[a] = bool(hit[a].sum() >= need and ratio <= 1 / 3)
        print(f"\n{a}: hits {int(hit[a].sum())} of {len(d)} (>= {need}); evaluations against the exact version on {len(ks)} starts: "
              f"total {ratio:.3f} (<= 0.333), tempering {E[:, 0].sum() / B[:, 0].sum():.3f}, repair {E[:, 1].sum() / B[:, 1].sum():.3f}; "
              f"time {E[:, 2].sum() / B[:, 2].sum():.3f}; stages {E[:, 3].mean():.1f} vs {B[:, 3].mean():.1f}; exact version: repair share of "
              f"evaluations {B[:, 1].sum() / (B[:, 0] + B[:, 1]).sum():.2f} -> {'PASS' if verdict[a] else 'FAIL'}")
        print(f"   against the exact repair arm: fits gained {int((hit[a] & ~hit['repair']).sum())}, lost {int((hit['repair'] & ~hit[a]).sum())}")
        for i in d.index[~hit[a]]:
            print(f"    miss {d.at[i, 'dataset']} {d.at[i, 'seed']} K {d.at[i, 'K']}: gap {d.at[i, f'{a}_kl'] - best[i]:.3f}"
                  f" (exact repair {d.at[i, 'repair_kl'] - best[i]:.3f})")
    print("\nVERDICT", {a: ("PASS" if v else "FAIL") for a, v in verdict.items()})


def early20(paths):
    """Sec. 50.89 (rule fixed there): early4 at 20 features, against sec. 50.87's exact repair arm. PASS if within 0.02
    nats of the overall best (all arms run on these fits) in >= 54 of 60 and in at most 2 fits fewer than the exact
    repair. Time per start (same cluster) reported, no gate."""
    import json
    files = lambda pat: [f for p in paths for f in sorted(glob.glob(os.path.join(p, pat)))]
    key = ["dataset", "seed", "gsize", "K"]
    read = lambda pat: pd.concat([pd.read_csv(f) for f in files(pat)], ignore_index=True).query("gsize == 4")
    d = _join(read("A2F_*.csv"), ("repair", "brep", "early4"))
    d = d.merge(read("A2S_*.csv")[key + ["cur_tv"] + [f"{a}_kl" for a in ARMS]], on=key, how="left", validate="1:1")
    d = d.merge(read("A2A_*.csv").groupby(key, as_index=False).first()[key + [f"{a}_kl" for a in NEW] + ["whole_tv"]],
                on=key, how="left", validate="1:1")
    arms = ("early4", "repair", "brep") + NEW + ARMS
    best = d[[f"{a}_kl" for a in arms]].min(axis=1)
    hit = {a: d[f"{a}_kl"] - best <= 0.02 for a in arms}
    print("fits", len(d), d.groupby("K").size().to_dict(), "| complete per arm",
          {a: int(d[f"{a}_kl"].notna().sum()) for a in ("early4", "repair", "brep")})
    rows = []
    for a in ("early4", "repair", "brep", "whole"):
        rows.append(dict(arm=a, hits=int(hit[a].sum()), **{f"K{K}": int(hit[a][g.index].sum()) for K, g in d.groupby("K")},
                         mean_gap=float((d[f"{a}_kl"] - best).mean()), tv=float(d[f"{a}_tv"].mean())))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    sec = {}
    for f in files("A2F_g4_*.json"):
        b = os.path.basename(f)[:-5].split("_")
        for s, ar in json.load(open(f)).items():
            for a, rs in ar.items():
                for r in rs:
                    sec.setdefault(a, {})[(b[3], int(s), int(b[2][1:]), r["start"])] = r["sec"]
    for a in ("early4", "brep"):
        ks = [k for k in sec.get(a, {}) if k in sec.get("repair", {})]
        for K in (None, 2, 3, 4):
            kk = [k for k in ks if K in (None, k[2])]
            if kk:
                print(f"time {a} / exact repair{'' if K is None else f', K {K}'}: {sum(sec[a][k] for k in kk) / sum(sec['repair'][k] for k in kk):.3f}"
                      f" ({len(kk)} starts; mean hours per fit of 5 starts {5 * np.mean([sec[a][k] for k in kk]) / 3600:.2f}"
                      f" vs {5 * np.mean([sec['repair'][k] for k in kk]) / 3600:.2f})")
    print(f"early4 against exact repair: gained {int((hit['early4'] & ~hit['repair']).sum())}, lost {int((hit['repair'] & ~hit['early4']).sum())}")
    for i in d.index[~hit["early4"]]:
        print(f"    miss {d.at[i, 'dataset']} {d.at[i, 'seed']} K {d.at[i, 'K']}: gap {d.at[i, 'early4_kl'] - best[i]:.3f} (exact repair {d.at[i, 'repair_kl'] - best[i]:.3f})")
    done = bool(d[["early4_kl", "repair_kl", "brep_kl"]].notna().all().all() and len(d) == 60)
    ok = done and hit["early4"].sum() >= 54 and hit["early4"].sum() >= hit["repair"].sum() - 2
    print("VERDICT", {"early4": "PASS" if ok else "FAIL" if done else "incomplete"})


def bestw(paths):
    """Sec. 50.91 (rule fixed there): brepw and early4w (placed components started at their best weight), each at 15 and 20
    features. PASS: within 0.02 nats of the overall best in >= 54 of 60, in at most 2 fits fewer than the exact repair,
    and no lost step among those that started below the old KL (user decision 2026-12-17, sec. 50.92, before any 20-feature
    result; as first written: weight < 0.01, computed fall > 0.001, KL falls by less than half of it = column 'lost')."""
    import json
    files = lambda pat: [f for p in paths for f in sorted(glob.glob(os.path.join(p, pat)))]
    key = ["dataset", "seed", "gsize", "K"]
    read = lambda pat: pd.concat([pd.read_csv(f) for f in files(pat)], ignore_index=True)
    mine = ("repair", "early4", "brep", "build", "early3", "t003", "t03", "early4w", "brepw")
    d = _join(read("A2F_*.csv"), mine)
    o = read("A2S_*.csv").groupby(key, as_index=False).first()
    w = read("A2A_*.csv").groupby(key, as_index=False).first()
    d = d.drop(columns="exact_n05").merge(o[key + ["cur_tv", "exact_n05"] + [f"{a}_kl" for a in ARMS]], on=key, how="left", validate="1:1")
    d = d.merge(w[key + [f"{a}_kl" for a in NEW]], on=key, how="left", validate="1:1")
    arms = [a for a in mine + NEW + ARMS if f"{a}_kl" in d]
    best = d[[f"{a}_kl" for a in arms]].min(axis=1)
    old = d[[f"{a}_kl" for a in arms if a not in ("early4w", "brepw")]].min(axis=1)
    hit = {a: d[f"{a}_kl"] - best <= 0.02 for a in arms}
    st = {}
    for f in files("A2F_*.json"):
        gs = int(os.path.basename(f).split("_")[1][1:])
        for s, ar in json.load(open(f)).items():
            for a, rs in ar.items():
                for r in rs if a in mine else []:
                    c = st.setdefault((gs, a), dict(steps=0, lost=0, kept=0, adds=0, adds_lost=0, full=0, below=0, below_rej=0))
                    if not isinstance(r.get("steps"), list):
                        continue
                    b = r.get("build", [])
                    for u, v in zip(b[:-1], b[1:]):
                        c["adds"] += 1; c["adds_lost"] += int(v["gain"] > 1e-3 and u["F"] - v["F"] < v["gain"] / 2)
                    for x in r["steps"] if a not in ("build",) else []:
                        c["steps"] += 1; c["kept"] += int(x["kept"])
                        c["lost"] += int(x["moved_weight"] < 0.01 and x["gain"] > 1e-3 and x["F0"] - x["F"] < x["gain"] / 2)
                        if "F_start" in x:                             # added after the 15-feature half: the guaranteed steps
                            c["below"] += int(x["F_start"] < x["F0"] - 1e-6)
                            c["below_rej"] += int(x["F_start"] < x["F0"] - 1e-6 and not x["kept"])
                    c["full"] += int(a != "build" and len(r["steps"]) > 0 and r["steps"][-1]["kept"])
    verdict = {}
    for gs, g in d.groupby("gsize"):
        i = g.index; rows = []
        for a in ("repair", "early4", "early4w", "brep", "brepw"):
            if f"{a}_kl" not in g or not g[f"{a}_kl"].notna().any():
                continue
            one = np.array([[float(v) - b for v in str(t).split(";")] for t, b in zip(g[f"{a}_kl_starts"], best[i]) if str(t) != "nan"]) <= 0.02
            c = st[gs, a]; e = g[g.exact_n05 >= g.K]
            rows.append(dict(arm=a, n=int(g[f"{a}_kl"].notna().sum()), hits=int(hit[a][i].sum()),
                             **{f"K{K}": int(hit[a][k.index].sum()) for K, k in g.groupby("K")}, one_start=float(one.mean()),
                             mean_gap=float((g[f"{a}_kl"] - best[i]).mean()), tv=float(g[f"{a}_tv"].mean()),
                             copies=f"{e[f'{a}_copies'].sum():.0f}/{e[f'{a}_live'].sum():.0f}", hours=float(g[f"{a}_sec"].mean() / 3600),
                             steps=c["steps"], kept=c["kept"], lost=c["lost"], adds=c["adds"], adds_lost=c["adds_lost"], at_cap=c["full"]))
        print(f"\n==== {5 * gs} features, {len(g)} fits; the new arms lower the best by > 0.02 nats in {int((old[i] - best[i] > 0.02).sum())} fits")
        print(pd.DataFrame(rows).round(4).to_string(index=False))
        for a, b in (("early4w", "early4"), ("brepw", "brep")):
            if f"{a}_kl" not in g or not g[f"{a}_kl"].notna().any():
                continue
            h, n = hit[a][i], int(g[f"{a}_kl"].notna().sum()); c = st[gs, a]
            r = dict(need54=int(h.sum()) >= 54, two_fewer=int(h.sum()) >= int(hit["repair"][i].sum()) - 2, none_lost=c["below_rej"] + c["adds_lost"] == 0)
            verdict[f"{a} {5 * gs}"] = ("PASS" if all(r.values()) else "FAIL") if n == 60 else "incomplete"
            tv = g.groupby(["K", "dataset"])[[f"{a}_tv", "cur_tv"]].mean()
            print(f"  {a}: {r}; against {b}: gained {int((h & ~hit[b][i]).sum())}, lost {int((hit[b][i] & ~h).sum())}; against the exact repair: gained "
                  f"{int((h & ~hit['repair'][i]).sum())}, lost {int((hit['repair'][i] & ~h).sum())}; group distance below the current family's in "
                  f"{int((tv[f'{a}_tv'] < tv.cur_tv).sum())} of {len(tv)} cells")
            bf = np.array([[float(v) - m for v in str(t).split(";")] for t, m in zip(g[f"{a}_kl_before"], best[i]) if str(t) != "nan"])
            print(f"     steps that started below the old KL: {c['below']}, rejected {c['below_rej']}; before the repair step: within 0.02 in "
                  f"{int((bf.min(1) <= 0.02).sum())} fits, one start {(bf <= 0.02).mean():.1%}")
            for j in i[~h]:
                print(f"    miss {d.at[j, 'dataset']} {d.at[j, 'seed']} K {d.at[j, 'K']}: gap {d.at[j, f'{a}_kl'] - best[j]:.3f} (exact repair {d.at[j, 'repair_kl'] - best[j]:.3f}, "
                      f"{b} {d.at[j, f'{b}_kl'] - best[j]:.3f}); sets {d.at[j, f'{a}_comps']}")
    print("\nVERDICT", verdict)


def confirm_new(paths):
    """Sec. 50.98 (rule fixed there, before any of these fits): new problems (seeds 11-20) at 15 and 20 features.
    Reference: lowest KL over exact repair, early4w, build-up with and without repair, and the starts from the exact
    posterior. PASS, each size: within 0.02 nats of it in >= 54 of 60 fits and in at most 2 fits fewer than the exact
    repair. Applied to the build-up alone; to the build-up with repair only if the build-up alone fails. The three public
    data sets: reported, no rule."""
    f = [x for p in paths for x in sorted(glob.glob(os.path.join(p, "A2F_*.csv")))]
    arms = ("repair", "early4w", "brepw", "buildw", "post")
    d = _join(pd.concat([pd.read_csv(x) for x in f], ignore_index=True), arms)
    d = d[(d.seed >= 11) | (d.seed == 0)].reset_index(drop=True)
    best = d[[f"{a}_kl" for a in arms]].min(axis=1); full = d[[f"{a}_kl" for a in arms]].notna().all(axis=1)
    print(f"{len(d)} fits, {int((~full).sum())} incomplete" + (": " + str(d.loc[~full, ["dataset", "seed", "gsize", "K"]].values.tolist()) if (~full).any() else ""))
    verdict = {}
    for gs, g in d[full].groupby("gsize"):
        i = g.index; rows = []
        for a in arms:
            gap = g[f"{a}_kl"] - best[i]
            one = np.array([[float(v) - b for v in str(t).split(";")] for t, b in zip(g[f"{a}_kl_starts"], best[i])]) <= 0.02
            e = g[g.exact_n05 >= g.K]
            rows.append(dict(arm=a, n=len(g), hits=int((gap <= 0.02).sum()), **{f"K{K}": int((gap[k.index] <= 0.02).sum()) for K, k in g.groupby("K")},
                             one_start=float(one.mean()), mean_gap=float(gap.mean()), max_gap=float(gap.max()), tv=float(g[f"{a}_tv"].mean()),
                             copies=f"{e[f'{a}_copies'].sum():.0f}/{e[f'{a}_live'].sum():.0f}", hours=float(g[f"{a}_sec"].mean() / 3600),
                             kl=float(g[f"{a}_kl"].median()), nsets=float(g[f"{a}_nsets"].median())))
        r = pd.DataFrame(rows).set_index("arm")
        print("\n==== " + (f"{5 * gs} features, {len(g)} fits" if gs > 1 else f"public data sets, {len(g)} fits (no rule)"))
        print(r.round(4).to_string())
        print("median number of single sets needed to match the build-up alone, by K:", g.groupby("K").buildw_nsets.median().to_dict(),
              "; range", int(g.buildw_nsets.min()), "to", int(g.buildw_nsets.max()))
        for a in ("buildw", "brepw"):
            if gs > 1:
                ok = r.hits[a] >= 54 and r.hits[a] >= r.hits["repair"] - 2
                verdict[f"{a} {5 * gs}"] = ("PASS" if ok else "FAIL") if len(g) == 60 else "incomplete"
            for j in i[(g[f"{a}_kl"] - best[i]) > 0.02]:
                print(f"    {a} misses {d.at[j, 'dataset']} {d.at[j, 'seed']} K {d.at[j, 'K']}: gap {d.at[j, f'{a}_kl'] - best[j]:.3f}; others "
                      + ", ".join(f"{b} {d.at[j, f'{b}_kl'] - best[j]:.3f}" for b in arms if b != a) + f"; sets {d.at[j, f'{a}_comps']}")
    print("\nVERDICT", verdict)


def listed(paths):
    """Sec. 50.101 (rule fixed there, before any of these fits): the build-up alone with only listed sets scored (lbuild) on
    the 120 new problems. Reference: the sec. 50.99 best (min over repair, early4w, brepw, buildw, post; A2F_* files).
    PASS, each size: the exact KL of lbuild's chosen start within 0.02 nats of it in >= 54 of 60 fits. xbuild0 (exact
    build-up, first component started as in lbuild) and buildw shown beside it; public sets reported, no rule."""
    ref_arms = ("repair", "early4w", "brepw", "buildw", "post")
    f = [x for p in paths for x in sorted(glob.glob(os.path.join(p, "A2F_*.csv")))]
    r = _join(pd.concat([pd.read_csv(x) for x in f], ignore_index=True), ref_arms)
    r = r[(r.seed >= 11) | (r.seed == 0)]
    r["ref"] = r[[f"{a}_kl" for a in ref_arms]].min(axis=1)
    key = ["dataset", "seed", "gsize", "K"]
    l = pd.concat([pd.read_csv(x) for p in paths for x in sorted(glob.glob(os.path.join(p, "A2L_*.csv")))], ignore_index=True)
    d = l.merge(r[key + ["ref", "buildw_kl", "buildw_sec"]], on=key, how="left", validate="1:1")
    print(f"{len(d)} fits; without reference: {int(d.ref.isna().sum())}")
    verdict = {}
    for gs, g in d.groupby("gsize"):
        rows = []
        for a in ("lbuild", "xbuild0", "buildw"):
            if f"{a}_kl" not in g or g[f"{a}_kl"].isna().all():
                continue
            gap = g[f"{a}_kl"] - g.ref
            rows.append(dict(arm=a, n=int(g[f"{a}_kl"].notna().sum()), hits=int((gap <= 0.02).sum()),
                             **{f"K{K}": int((gap[k.index] <= 0.02).sum()) for K, k in g.groupby("K")},
                             mean_gap=float(gap.mean()), max_gap=float(gap.max()), sec_median=float(g[f"{a}_sec"].median())))
        t = pd.DataFrame(rows).set_index("arm")
        print("\n==== " + (f"{5 * gs} features, {len(g)} fits" if gs > 1 else f"public data sets, {len(g)} fits (no rule)"))
        print(t.round(4).to_string())
        if "lbuild_kl" in g:
            by_exact = int(((g.lbuild_kl_bestexact - g.ref) <= 0.02).sum())
            print(f"lbuild: hits if the start were chosen by the exact KL {by_exact}; chosen start not the exact best in "
                  f"{int((g.lbuild_kl > g.lbuild_kl_bestexact + 1e-6).sum())} fits")
            print(f"lbuild list: largest {int(g.lbuild_n_list_max.max())} sets (median of per-fit maxima {g.lbuild_n_list_max.median():.0f}); "
                  f"q's mass off the list max {g.lbuild_left_max.max():.1e}; smallest component coverage {g.lbuild_cov_min.min():.4f}; "
                  f"fits still growing at the last round {int(g.lbuild_grew.sum())}; sets scored median {g.lbuild_n_scored.median():.0f} "
                  f"of {2 ** int(g.p.iloc[0])}; log Z - log Z^ max {g.lbuild_logZ_gap.max():.3f}")
            for j in g.index[(g.lbuild_kl - g.ref) > 0.02]:
                print(f"    lbuild misses {d.at[j, 'dataset']} {d.at[j, 'seed']} K {d.at[j, 'K']}: gap {d.at[j, 'lbuild_kl'] - d.at[j, 'ref']:.3f}"
                      f" (best start {d.at[j, 'lbuild_kl_bestexact'] - d.at[j, 'ref']:.3f}); xbuild0 {d.get('xbuild0_kl', pd.Series(np.nan, d.index))[j] - d.at[j, 'ref']:.3f};"
                      f" buildw {d.at[j, 'buildw_kl'] - d.at[j, 'ref']:.3f}; sets {d.at[j, 'lbuild_comps']}")
            if gs > 1:
                n = int(g.lbuild_kl.notna().sum())
                verdict[f"lbuild {5 * gs}"] = ("PASS" if t.hits["lbuild"] >= 54 else "FAIL") if n == 60 else f"incomplete ({n})"
    print("\nVERDICT", verdict)


def factorial(paths):
    """Sec. 50.103 (rules fixed there, before any of these fits). Combinations noise-slab-rate (given/int, one/noise,
    fixed/int); given-one-fixed = sec. 50.102 rerun (its reference: the sec. 50.99 arms, A2F_* files).
    Rule 1, each combination and size: lbuild within 0.02 nats of the best known fit (min over lbuild, brepw, buildw,
    post under that combination's target) in >= 54 of 60. Rule 2: mean planted effects in the union of lbuild's live
    components at most 0.1 below the current combination's, mean union size at most 1 above. Reported, no rule: the
    2x2x2 effects (paired by problem, problems with all 8 combinations), the exact posterior's planted inclusion and
    expected size, the posterior noise level; public sets without rule. Decision (proposed): int-noise-int is the default
    if it passes both rules at both sizes; an integrated-noise combination finding > 0.1 more planted effects is
    reported for the user."""
    key = ["dataset", "seed", "gsize", "K"]
    X = pd.concat([pd.read_csv(x) for p in paths for x in sorted(glob.glob(os.path.join(p, "A2X_*.csv")))], ignore_index=True)
    assert not X.duplicated(key + ["combo"]).any(), "duplicate fits"
    ref_arms = ("repair", "early4w", "brepw", "buildw", "post")
    f = [x for p in paths for x in sorted(glob.glob(os.path.join(p, "A2F_*.csv")))]
    r = _join(pd.concat([pd.read_csv(x) for x in f], ignore_index=True), ref_arms)
    r = r[(r.seed >= 11) | (r.seed == 0)]
    r["ref99"] = r[[f"{a}_kl" for a in ref_arms]].min(axis=1)
    X = X.merge(r[key + ["ref99"]], on=key, how="left", validate="m:1")
    own = X[[c for c in ("lbuild_kl", "brepw_kl", "buildw_kl", "post_kl") if c in X]].min(axis=1)
    base = X.combo == "given-one-fixed"
    X["ref"] = np.where(base, np.minimum(X.ref99, X.lbuild_kl), own)
    X["gap"] = X.lbuild_kl - X.ref; X["hit"] = (X.gap <= 0.02).astype(float)
    X["noise_ratio"] = X.noise_sd_post / X.sigma_true
    print(f"{len(X)} fits; sets reaching a grid edge {int(X.grid_edge.sum())}; base fits without sec. 50.99 reference "
          f"{int((base & X.ref99.isna()).sum())}")
    L = pd.concat([pd.read_csv(x) for p in paths for x in sorted(glob.glob(os.path.join(p, "A2L_*.csv")))], ignore_index=True)
    b = X[base].merge(L[key + ["lbuild_kl", "lbuild_comps"]], on=key, suffixes=("", "_102"), how="left", validate="1:1")
    sets = lambda c: sorted(x.split(":")[1] for x in str(c).split(";") if x)
    b = b[b.lbuild_kl_102.notna()]
    dk = (b.lbuild_kl - b.lbuild_kl_102).abs()
    print(f"rerun of sec. 50.102: {len(b)} fits matched, max |KL diff| {dk.max():.1e}, live sets differ in "
          f"{int(sum(sets(u) != sets(v) for u, v in zip(b.lbuild_comps, b.lbuild_comps_102)))}")
    combos = [f"{a}-{c}-{d}" for a in ("given", "int") for c in ("one", "noise") for d in ("fixed", "int")]
    verdict = {}
    for gs, g in X.groupby("gsize"):
        size = f"{5 * gs} features" if gs > 1 else "public data sets (no rule)"
        bg = g[g.combo == "given-one-fixed"]
        rows = []
        for c in combos:
            h = g[g.combo == c]
            if not len(h):
                continue
            row = dict(combo=c, n=len(h), hits=int(h.hit.sum()), **{f"K{K}": int(k.hit.sum()) for K, k in h.groupby("K")},
                       mean_gap=h.gap.mean(), max_gap=h.gap.max(), union=h.lbuild_union.mean(),
                       exact_pip=h.pip_planted.mean(), exact_size=h.exact_size.mean(), noise_ratio=h.noise_ratio.mean(),
                       sec_median=h.sec.median())
            if gs > 1:
                row["found"] = h.lbuild_found.mean()
                d_found = h.lbuild_found.mean() - bg.lbuild_found.mean(); d_union = h.lbuild_union.mean() - bg.lbuild_union.mean()
                r1 = ("PASS" if row["hits"] >= 54 else "FAIL") if len(h) == 60 else f"incomplete ({len(h)})"
                r2 = ("PASS" if d_found >= -0.1 and d_union <= 1 else "FAIL") if len(h) == 60 and len(bg) == 60 else "incomplete"
                row.update(d_found=d_found, d_union=d_union, rule1=r1, rule2=r2)
                verdict[f"{c} {5 * gs}"] = f"rule 1 {r1}, rule 2 {r2}"
            rows.append(row)
        t = pd.DataFrame(rows).set_index("combo")
        print(f"\n==== {size}, {g[['dataset', 'seed', 'K']].drop_duplicates().shape[0]} problems")
        print(t.round(3).to_string())
        for j in g.index[(g.gap > 0.02) & (g.gsize > 1)]:
            print(f"    miss {g.at[j, 'combo']} {g.at[j, 'dataset']} {g.at[j, 'seed']} K {g.at[j, 'K']}: gap {g.at[j, 'gap']:.3f} "
                  f"(best start {g.at[j, 'lbuild_kl_bestexact'] - g.at[j, 'ref']:.3f}); sets {g.at[j, 'lbuild_comps']}")
        if gs == 1:
            continue
        vals = ["lbuild_found", "lbuild_union", "hit", "gap", "pip_planted", "exact_size"]
        W = g.set_index(["dataset", "seed", "K", "combo"])[vals].unstack("combo")
        full = W.reindex(columns=pd.MultiIndex.from_product([vals, combos])).dropna()
        if not len(full):
            print("no problem with all 8 combinations yet"); continue
        print(f"effects (+1 = Mai et al.'s level: noise integrated, slab = noise, rate integrated), {len(full)} problems "
              f"with all 8 combinations; mean (standard error)")
        sign = {c: dict(zip("ABC", [1 if c.split("-")[0] == "int" else -1, 1 if c.split("-")[1] == "noise" else -1,
                                    1 if c.split("-")[2] == "int" else -1])) for c in combos}
        eff = {}
        for e in ("A", "B", "C", "AB", "AC", "BC", "ABC"):
            for m in vals:
                v = sum(full[(m, c)] * np.prod([sign[c][x] for x in e]) for c in combos) / 4
                eff.setdefault(e, {})[m] = f"{v.mean():+.3f} ({v.std(ddof=1) / np.sqrt(len(v)):.3f})"
        print(pd.DataFrame(eff).T.rename(index=dict(A="noise", B="slab", C="rate", AB="noise x slab", AC="noise x rate",
                                                    BC="slab x rate", ABC="three-way")).to_string())
    print("\nVERDICT", verdict)
    mai = [verdict.get(f"int-noise-int {n}", "") for n in (15, 20)]
    print("Decision rule (proposed in sec. 50.103):", "int-noise-int passes both rules at both sizes"
          if all(v == "rule 1 PASS, rule 2 PASS" for v in mai) else f"int-noise-int does not pass everywhere: {mai}")
    for gs, g in X[X.gsize > 1].groupby("gsize"):
        m = g.groupby("combo").lbuild_found.mean()
        better = [c for c in m.index if c.startswith("int") and c != "int-noise-int" and m[c] > m.get("int-noise-int", np.inf) + 0.1]
        if better:
            print(f"  {5 * gs} features: integrated-noise combinations finding > 0.1 more planted effects than int-noise-int: {better}")


def sizeprior(paths):
    """Sec. 50.107 (rules fixed there, before any of these fits). Arms int-{noise,one}-int-m{2,5,10} on seeds 21-30.
    Rule 1, each arm and size: lbuild within 0.02 nats of the best known fit (min over lbuild, buildw, brepw, post under
    that arm's target) in >= 54 of 60. Rule 2, each slab and size: at m 2 and at m 10, mean planted effects found
    within 0.25 of m 5 and mean union at most 1 larger (same problems). The m 5 tied arm passing rule 1 at both sizes
    confirms the sec. 50.104 default on fresh problems. Reported: exact expected size, planted inclusion, noise / truth."""
    X = pd.concat([pd.read_csv(x) for p in paths for x in sorted(glob.glob(os.path.join(p, "A2M_*.csv")))], ignore_index=True)
    key = ["dataset", "seed", "gsize", "K"]
    assert not X.duplicated(key + ["combo"]).any(), "duplicate fits"
    X["ref"] = X[["lbuild_kl", "buildw_kl", "brepw_kl", "post_kl"]].min(axis=1)
    X["gap"] = X.lbuild_kl - X.ref; X["hit"] = (X.gap <= 0.02).astype(float)
    X["noise_ratio"] = X.noise_sd_post / X.sigma_true
    X["slab_"] = X.combo.str.split("-").str[1]; X["m_"] = X.combo.str.extract(r"-m([0-9.]+)$")[0].astype(float)
    print(f"{len(X)} fits, seeds {sorted(X.seed.unique())}; sets reaching a grid edge {int(X.grid_edge.sum())}")
    verdict = {}
    for gs, g in X.groupby("gsize"):
        rows = []
        for (sl, m), h in g.groupby(["slab_", "m_"]):
            r1 = ("PASS" if h.hit.sum() >= 54 else "FAIL") if len(h) == 60 else f"incomplete ({len(h)})"
            verdict[f"rule 1 {sl} m{m:g} {5 * gs}"] = r1
            rows.append(dict(slab=sl, m=m, n=len(h), hits=int(h.hit.sum()), **{f"K{K}": int(k.hit.sum()) for K, k in h.groupby("K")},
                             mean_gap=h.gap.mean(), max_gap=h.gap.max(), found=h.lbuild_found.mean(), union=h.lbuild_union.mean(),
                             exact_size=h.exact_size.mean(), exact_pip=h.pip_planted.mean(), noise_ratio=h.noise_ratio.mean(),
                             sec_median=h.sec.median(), rule1=r1))
        print(f"\n==== {5 * gs} features"); print(pd.DataFrame(rows).set_index(["slab", "m"]).round(3).to_string())
        for sl, h in g.groupby("slab_"):
            W = h.set_index(key + ["m_"])[["lbuild_found", "lbuild_union"]].unstack("m_").dropna()
            for m in (2.0, 10.0):
                if len(W) < 60 or (("lbuild_found", m) not in W):
                    verdict[f"rule 2 {sl} m{m:g} {5 * gs}"] = f"incomplete ({len(W)})"; continue
                df = W[("lbuild_found", m)] - W[("lbuild_found", 5.0)]; du = W[("lbuild_union", m)] - W[("lbuild_union", 5.0)]
                ok = abs(df.mean()) <= 0.25 and du.mean() <= 1
                verdict[f"rule 2 {sl} m{m:g} {5 * gs}"] = "PASS" if ok else "FAIL"
                print(f"  {sl}, m {m:g} vs 5: found {df.mean():+.3f} (s.e. {df.std(ddof=1) / np.sqrt(len(df)):.3f}), union "
                      f"{du.mean():+.3f} (s.e. {du.std(ddof=1) / np.sqrt(len(du)):.3f}) -> {verdict[f'rule 2 {sl} m{m:g} {5 * gs}']}")
        for j in g.index[g.gap > 0.02]:
            print(f"    miss {g.at[j, 'combo']} {g.at[j, 'dataset']} {g.at[j, 'seed']} K {g.at[j, 'K']}: gap {g.at[j, 'gap']:.3f} "
                  f"(best start {g.at[j, 'lbuild_kl_bestexact'] - g.at[j, 'ref']:.3f}); sets {g.at[j, 'lbuild_comps']}")
    print("\nVERDICT", verdict)
    d = [verdict.get(f"rule 1 noise m5 {n}") for n in (15, 20)]
    print("sec. 50.104 default on fresh problems (int-noise-int, m 5, rule 1 at both sizes):", d)


def startcheck(new, old):
    """Sec. 50.108 check (rule fixed there before any of these fits): the listed build-up with every search started from
    the 5 largest entries of its random block (A2S_*, int-noise-int, seeds 11-20) against sec. 50.104's fits of the same
    problems (A2X_*). Best known = min over sec. 50.104's lbuild, buildw, brepw, post and the new lbuild. PASS, each size:
    the new lbuild within 0.02 nats of the best known in >= 54 of 60. Reported: the old start's count on the same
    reference, found / union both starts, time."""
    N = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(os.path.join(new, "A2S_*.csv")))], ignore_index=True)
    O = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(os.path.join(old, "A2X_*.csv")))], ignore_index=True)
    key = ["dataset", "seed", "gsize", "K"]
    O = O[(O.combo == "int-noise-int") & O.dataset.isin(["diabetes", "preterm"])]
    N = N[N.combo == "int-noise-int"]
    assert not N.duplicated(key).any() and not O.duplicated(key).any(), "duplicate fits"
    assert (N.start_size == 5).all(), "new fits must use start size 5"
    J = O.set_index(key)[["lbuild_kl", "buildw_kl", "brepw_kl", "post_kl", "lbuild_found", "lbuild_union", "lbuild_sec",
                          "exact_size"]].join(N.set_index(key)[["lbuild_kl", "lbuild_found", "lbuild_union", "lbuild_sec",
                                                                "lbuild_comps", "lbuild_kl_bestexact"]], rsuffix="_new", how="inner")
    J["ref"] = J[["lbuild_kl", "buildw_kl", "brepw_kl", "post_kl", "lbuild_kl_new"]].min(axis=1)
    J["gap_new"] = J.lbuild_kl_new - J.ref; J["gap_old"] = J.lbuild_kl - J.ref
    print(f"{len(J)} problems with both starts (new {len(N)}, old {len(O)})")
    verdict = {}
    for gs, g in J.groupby(level="gsize"):
        hn, ho = int((g.gap_new <= 0.02).sum()), int((g.gap_old <= 0.02).sum())
        verdict[5 * gs] = ("PASS" if hn >= 54 else "FAIL") if len(g) == 60 else f"incomplete ({len(g)})"
        byK = {K: int((h.gap_new <= 0.02).sum()) for K, h in g.groupby(level="K")}
        print(f"\n==== {5 * gs} features: new start {hn} of {len(g)} (K {byK}), old start {ho}; mean gap new "
              f"{g.gap_new.mean():.4f} old {g.gap_old.mean():.4f}; new better by > 0.02 in {int((g.gap_old - g.gap_new > 0.02).sum())}, "
              f"worse by > 0.02 in {int((g.gap_new - g.gap_old > 0.02).sum())}")
        print(f"  found new {g.lbuild_found_new.mean():.3f} old {g.lbuild_found.mean():.3f}; union new "
              f"{g.lbuild_union_new.mean():.3f} old {g.lbuild_union.mean():.3f}; lbuild seconds median new "
              f"{g.lbuild_sec_new.median():.1f} old {g.lbuild_sec.median():.1f} -> {verdict[5 * gs]}")
        for j in g.index[g.gap_new > 0.02]:
            print(f"    miss {j}: gap {g.at[j, 'gap_new']:.3f} (old {g.at[j, 'gap_old']:.3f}, best start "
                  f"{g.at[j, 'lbuild_kl_bestexact'] - g.at[j, 'ref']:.3f}); sets {g.at[j, 'lbuild_comps']}")
    print("\nVERDICT", verdict)


if __name__ == "__main__":
    if "--sizeprior" in sys.argv:
        sizeprior([x for x in sys.argv[1:] if x != "--sizeprior"])
    elif "--startcheck" in sys.argv:          # --startcheck <dir with A2S_*> <dir with A2X_* of sec. 50.104>
        startcheck(*[x for x in sys.argv[1:] if x != "--startcheck"])
    elif "--factorial" in sys.argv:
        factorial([x for x in sys.argv[1:] if x != "--factorial"])
    elif "--listed" in sys.argv:
        listed([x for x in sys.argv[1:] if x != "--listed"])
    elif "--confirm-new" in sys.argv:
        confirm_new([x for x in sys.argv[1:] if x != "--confirm-new"])
    elif "--bestw" in sys.argv:
        bestw([x for x in sys.argv[1:] if x != "--bestw"])
    elif "--early20" in sys.argv:
        early20([x for x in sys.argv[1:] if x != "--early20"])
    elif "--early" in sys.argv:
        early([x for x in sys.argv[1:] if x != "--early"])
    elif "--confirm" in sys.argv:
        confirm([x for x in sys.argv[1:] if x != "--confirm"])
    elif "--fw" in sys.argv:
        fw([x for x in sys.argv[1:] if x != "--fw"])
    elif "--adaptive" in sys.argv:
        adaptive([x for x in sys.argv[1:] if x != "--adaptive"])
    elif "--starts" in sys.argv:
        starts([x for x in sys.argv[1:] if x != "--starts"])
    elif "--big" in sys.argv:
        big([x for x in sys.argv[1:] if x != "--big"][0])
    elif "--scarce" in sys.argv:
        scarce([x for x in sys.argv[1:] if x != "--scarce"][0])
    else:
        main()
