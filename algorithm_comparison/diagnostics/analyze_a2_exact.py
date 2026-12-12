"""Scores plan sec. 50.74 (rules fixed there). Usage: analyze_a2_exact.py <dir with A2_*.csv>
Sec. 50.76 (scarce components): analyze_a2_exact.py --scarce <dir with A2_K{2,3,4}_*.csv>
Sec. 50.79 (20 features): analyze_a2_exact.py --big <dir with A2_K*_*_s*.csv>"""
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


if __name__ == "__main__":
    if "--starts" in sys.argv:
        starts([x for x in sys.argv[1:] if x != "--starts"])
    elif "--big" in sys.argv:
        big([x for x in sys.argv[1:] if x != "--big"][0])
    elif "--scarce" in sys.argv:
        scarce([x for x in sys.argv[1:] if x != "--scarce"][0])
    else:
        main()
