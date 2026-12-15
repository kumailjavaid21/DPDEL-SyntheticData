"""Pilot v3 report: clustered stats, TOST, gates, figures, integrity, README, printed tables.
Usage: python experiments/report_v3.py [OUT]"""
import hashlib
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]  # fixed order
MORDER = ["REGEN", "SUBTRACT", "OURS-1", "OURS-0.5", "OURS-lam*"]
MCOL = dict(zip(MORDER, PAL))
CELLS = [("adult", 1.0), ("adult", 4.0), ("bank-marketing", 1.0), ("bank-marketing", 4.0)]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#666666", "text.color": "#191919", "axes.labelcolor": "#191919"})


def clus(df, keys, col):
    """seed-clustered: per-seed means -> mean, se = std/sqrt(k), k."""
    s = df.groupby(keys + ["seed"])[col].mean().reset_index()
    g = s.groupby(keys)[col]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["se"] = out["std"] / np.sqrt(out["count"])
    return out.rename(columns={"mean": col, "se": col + "_se", "count": "k"}).drop(columns="std")


def cval(df, cond, col):
    d = df
    for k, v in cond.items():
        d = d[d[k] == v]
    s = d.groupby("seed")[col].mean()
    return float(s.mean()), float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else np.nan, s


def tost(diffs, margin, alpha=0.05):
    k = len(diffs)
    m, se = float(np.mean(diffs)), float(np.std(diffs, ddof=1) / np.sqrt(k))
    df = k - 1
    tc = stats.t.ppf(1 - alpha, df)
    lo, hi = m - tc * se, m + tc * se
    p_lo = 1 - stats.t.cdf((m + margin) / se, df) if se > 0 else 0.0
    p_hi = stats.t.cdf((m - margin) / se, df) if se > 0 else 0.0
    return dict(mean_diff=m, se=se, df=df, ci90_lo=lo, ci90_hi=hi, p_lower=p_lo, p_upper=p_hi,
                equivalent=bool(lo > -margin and hi < margin))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(OUT):
    R = pd.read_csv(os.path.join(OUT, "runs_mst.csv"))
    A = pd.read_csv(os.path.join(OUT, "attacks.csv"))
    ST = pd.read_csv(os.path.join(OUT, "stream.csv"))
    SU = pd.read_csv(os.path.join(OUT, "stream_updates.csv"))
    L = pd.read_csv(os.path.join(OUT, "regime_large.csv"))
    AC = pd.read_csv(os.path.join(OUT, "accounting.csv"))
    aimp = os.path.join(OUT, "aim.csv")
    AIM = pd.read_csv(aimp) if os.path.exists(aimp) else None
    meta = json.load(open(os.path.join(OUT, "run_meta.json")))
    n_raw = len(R)
    R = R[R.trial < meta["flags"]["s1_trials"]]
    if not meta["flags"]["s1_lamstar"]:
        R = R[R.method != "OURS-lam*"]
    excluded = n_raw - len(R)  # rows run before the ladder reduced Stage 1 (kept in runs_mst.csv)
    methods = [m for m in MORDER if m in set(R.method)]
    K = ["dataset", "eps", "method"]

    # ---------------- summary
    cols1 = ["churn_multiset", "churn_aligned", "frac_edges_shared", "tree_changed", "pick_syn1", "pick_syn2",
             "marg_tv", "tstr_acc", "ms", "eps_del", "eps_rem", "eps_del_worst", "eps_rem_worst"]
    R["tree_changed"] = R["tree_changed"].astype(float)
    S1 = None
    for c in cols1:
        t = clus(R.replace([np.inf], np.nan) if c.startswith("eps") else R, K, c).drop(columns="k")
        S1 = t if S1 is None else S1.merge(t, on=K)
    best = {m: ("pick_syn1" if R[R.method == m].pick_syn1.mean() >= R[R.method == m].pick_syn2.mean() else "pick_syn2")
            for m in methods}
    S1["asyn_score_used"] = S1["method"].map(best)
    S1["pick_syn_best"] = [r[best[r.method]] for _, r in S1.iterrows()]
    S1["pick_syn_best_se"] = [r[best[r.method] + "_se"] for _, r in S1.iterrows()]
    cols2 = ["pick_marg_w", "ceil_marg_w", "pick_rem1", "ceil_rem1", "pick_rem2", "ceil_rem2", "overlap_x",
             "overlap_r", "frac_edges_shared"]
    S2 = None
    for c in cols2:
        t = clus(A, K, c).drop(columns="k")
        S2 = t if S2 is None else S2.merge(t, on=K)
    S2 = S2.rename(columns={"frac_edges_shared": "s2_frac_edges_shared", "frac_edges_shared_se": "s2_frac_edges_shared_se"})
    A["rem_gain"] = A["pick_rem2"] - A["pick_rem1"]
    S2 = S2.merge(clus(A, K, "rem_gain").drop(columns="k"), on=K)
    for a, c in (("pick_marg_w", "ceil_marg_w"), ("pick_rem1", "ceil_rem1"), ("pick_rem2", "ceil_rem2")):
        S2["tight_" + a] = (S2[a] - 0.5) / (S2[c] - 0.5)
    SUM = S2.merge(S1, on=K, how="left")
    SUM["method"] = pd.Categorical(SUM["method"], MORDER)
    SUM = SUM.sort_values(K).reset_index(drop=True)
    SUM.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    # ---------------- TOST
    trows = []
    for ds, e in CELLS:
        for m in ("OURS-1", "OURS-0.5", "OURS-lam*"):
            if m not in methods:
                continue
            for met, mar in (("tstr_acc", 0.01), ("marg_tv", 0.005)):
                a_ = R[(R.dataset == ds) & (R.eps == e) & (R.method == m)].groupby("seed")[met].mean()
                b_ = R[(R.dataset == ds) & (R.eps == e) & (R.method == "REGEN")].groupby("seed")[met].mean()
                dd = (a_ - b_).dropna()
                trows.append(dict(dataset=ds, eps=e, comparison=f"{m} - REGEN", metric=met, margin=mar,
                                  gated=m in ("OURS-1", "OURS-0.5"), k=len(dd), **tost(dd.values, mar)))
    T = pd.DataFrame(trows)
    T.to_csv(os.path.join(OUT, "tost.csv"), index=False)

    # ---------------- gates
    dec = []

    def add(g, ok, txt):
        dec.append(dict(gate=g, result=("PASS" if ok else "FAIL") if isinstance(ok, (bool, np.bool_)) else ok,
                        numbers=txt))

    g1, t1 = True, []
    for ds, e in CELLS:
        s = SUM[(SUM.dataset == ds) & (SUM.eps == e) & (SUM.method == "SUBTRACT")].iloc[0]
        ok = s.pick_syn_best >= 0.75 and s.pick_marg_w >= 0.95
        g1 &= ok
        t1.append(f"{ds} e{e:g}: A-SYN {s.pick_syn_best:.3f} ({best['SUBTRACT'][-1]}), A-MARG-W {s.pick_marg_w:.3f}")
    add("G1 pitfall on real MST", bool(g1), "; ".join(t1))

    g2a, t2 = True, []
    for ds, e in CELLS:
        s = SUM[(SUM.dataset == ds) & (SUM.eps == e) & (SUM.method == "OURS-1")].iloc[0]
        g2a &= s.pick_syn_best <= 0.55
        t2.append(f"{ds} e{e:g} {s.pick_syn_best:.3f}")
    viol, worst = [], -9
    for _, s in SUM.iterrows():
        for a, c in (("pick_marg_w", "ceil_marg_w"), ("pick_rem1", "ceil_rem1"), ("pick_rem2", "ceil_rem2")):
            mg = s[a] - (s[c] + 2 * s[a + "_se"])
            worst = max(worst, mg)
            if mg > 0:
                viol.append(f"{s.method} {s.dataset} e{s.eps:g} {a} {s[a]:.3f} > {s[c]:.3f}+2SE")
    add("G2 fix + sound accounting", bool(g2a and not viol),
        f"OURS-1 A-SYN ({best['OURS-1'][-1]}): " + ", ".join(t2) +
        f"; attack <= ceiling+2SE in {3 * len(SUM) - len(viol)}/{3 * len(SUM)} (max pick-(ceil+2SE) {worst:+.3f})"
        + (("; VIOLATIONS: " + "; ".join(viol)) if viol else ""))

    g3, t3 = True, []
    for ds, e in CELLS:
        o = SUM[(SUM.dataset == ds) & (SUM.eps == e) & (SUM.method == "OURS-1")].iloc[0].churn_multiset
        r = SUM[(SUM.dataset == ds) & (SUM.eps == e) & (SUM.method == "REGEN")].iloc[0].churn_multiset
        g3 &= o <= 0.5 * r
        t3.append(f"{ds} e{e:g} {o:.3f} vs {r:.3f} (x{r / o:.1f})")
    add("G3 churn on real MST", bool(g3), "; ".join(t3))

    TG = T[T.gated]
    add("G4 utility equivalence (TOST)", bool(TG.equivalent.all() and len(TG) == 16),
        f"{int(TG.equivalent.sum())}/{len(TG)} equivalent; worst |CI| edge: " +
        ", ".join(f"{r.comparison} {r.dataset} e{r.eps:g} {r.metric} [{r.ci90_lo:+.4f},{r.ci90_hi:+.4f}] m{r.margin}"
                  for _, r in TG[~TG.equivalent].iterrows()) if (~TG.equivalent).any() else
        f"{int(TG.equivalent.sum())}/{len(TG)} equivalent")

    g5, t5 = True, []
    for ds in ("adult", "bank-marketing"):
        m_, se, _ = cval(A, dict(dataset=ds, eps=4.0, method="REGEN"), "rem_gain")
        g5 &= m_ > 0 and m_ - 2 * se > 0
        t5.append(f"{ds}: {m_:+.4f} [{m_ - 2 * se:+.4f},{m_ + 2 * se:+.4f}]")
    add("G5 hidden cost real (REGEN, eps=4)", bool(g5), "; ".join(t5))

    g6, t6 = True, []
    for e in (1.0, 4.0):
        v = ST[(ST.eps == e) & ST.strategy.str.startswith("(v)")].cum_churn.mean()
        i = ST[(ST.eps == e) & ST.strategy.str.startswith("(i)")].cum_churn.mean()
        g6 &= v <= 0.5 * i
        t6.append(f"e{e:g}: (v) {v:.3f} vs (i) {i:.3f}")
    add("G6 batching across seeds", bool(g6), "; ".join(t6))

    s5 = meta.get("stage5", {})
    if AIM is None or s5.get("status") != "RUN":
        tm = s5.get("timing", {})
        add("G7 AIM", "NOT RUN", f"one AIM run exceeded the 5-min gate: aborted at {tm.get('sec', float('nan')):.0f}s after "
            f"{tm.get('rounds_done')} of <= {tm.get('planned_rounds')} rounds, budget used {tm.get('rho_used_frac', 0):.2f}")
    else:
        a4 = AIM[AIM.eps == 4.0]
        cr = a4[a4.method == "REGEN"].churn_multiset.mean() / a4[a4.method == "OURS-1"].churn_multiset.mean()
        sb = max(a4[a4.method == "SUBTRACT"].pick_syn1.mean(), a4[a4.method == "SUBTRACT"].pick_syn2.mean())
        ob = max(a4[a4.method == "OURS-1"].pick_syn1.mean(), a4[a4.method == "OURS-1"].pick_syn2.mean())
        add("G7 AIM", bool(cr >= 2 and sb >= 0.75 and ob <= 0.60), f"ratio {cr:.2f}, SUBTRACT A-SYN {sb:.3f}, OURS-1 {ob:.3f}")
    add("G8 compute <= 90 min", bool(meta["total_min"] <= 90), f"{meta['total_min']:.2f} min")
    D = pd.DataFrame(dec)
    core = D[D.gate.str[:2].isin(["G1", "G2", "G3", "G4", "G5", "G6", "G8"])]
    go = (core.result == "PASS").all()
    scope = "AIM in scope" if D[D.gate.str.startswith("G7")].result.iloc[0] == "PASS" else "paper scopes to MST-family"
    failed = ", ".join(core[core.result != "PASS"].gate.str[:2])
    D = pd.concat([D, pd.DataFrame([dict(gate="OVERALL", result="GO" if go else "NO-GO",
                                         numbers=(f"G1-G6, G8 all PASS; {scope}" if go else f"failed: {failed}; {scope}"))])])
    D.to_csv(os.path.join(OUT, "decision.csv"), index=False)

    # ---------------- also-report
    AC = AC.replace([np.inf], np.nan)
    acc_t = AC[AC.stage == 2].groupby(["dataset", "eps", "method"]).agg(
        rho=("rho", "first"), rho_rem_mean=("rho_rem", "mean"), rho_rem_max=("rho_rem", "max"),
        rho_rem_worst=("rho_rem_worst", "first"), rho_del_mean=("rho_del", "mean"), rho_del_max=("rho_del", "max"),
        rho_del_worst=("rho_del_worst", "first"), eps_rem_mean=("eps_rem", "mean"), eps_rem_max=("eps_rem", "max"),
        eps_rem_worst=("eps_rem_worst", "first"), eps_del_mean=("eps_del", "mean"), eps_del_max=("eps_del", "max"),
        eps_del_worst=("eps_del_worst", "first")).reset_index()
    acc_t["rem_over_rho_mean"] = acc_t.rho_rem_mean / acc_t.rho
    acc_t["rem_over_rho_worst"] = acc_t.rho_rem_worst / acc_t.rho
    acc_t["del_over_rho_mean"] = acc_t.rho_del_mean / acc_t.rho
    acc_t["del_over_rho_worst"] = acc_t.rho_del_worst / acc_t.rho
    acc_t.to_csv(os.path.join(OUT, "accounting_summary.csv"), index=False)
    STs = ST.groupby(["eps", "strategy"]).agg(cum_churn=("cum_churn", "mean"), cum_churn_sd=("cum_churn", "std"),
                                              mean_update_churn=("mean_update_churn", "mean"),
                                              eps_rem=("eps_rem", "mean"), eps_rem_worst=("eps_rem_worst", "mean"),
                                              eps_del_max=("eps_del_max", "mean"),
                                              eps_del_worst=("eps_del_worst", "mean"), seeds=("seed", "nunique")).reset_index()
    Ls = clus(L, ["eps", "method"], "churn_multiset")
    v2reg = pd.read_csv(os.path.join(ROOT, "results", "pilot_v2", "regime.csv"))  # read only

    # ---------------- figures
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (a, c, ttl) in zip(axs, (("pick_marg_w", "ceil_marg_w", "A-MARG-W (deleted)"),
                                     ("pick_rem1", "ceil_rem1", "A-REM one release"),
                                     ("pick_rem2", "ceil_rem2", "A-REM two releases"))):
        for m in MORDER:
            s = SUM[SUM.method == m]
            ax.errorbar(s[c], s[a], yerr=2 * s[a + "_se"], fmt="o", ms=5, color=MCOL[m], label=m, capsize=2, lw=1)
        ax.plot([0.5, 1], [0.5, 1], color="#666666", lw=1, ls="--")
        ax.set_xlim(0.5, 1.02); ax.set_ylim(0.4, 1.02)
        ax.set_xlabel("ceiling  Phi(sqrt(rho_realised/2))"); ax.set_title(ttl)
    axs[0].set_ylabel("pick rate (mean +- 2 SE, seed-clustered)")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("(a) Attack pick rate vs ceiling: points must sit on or below the dashed line", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_a_attack_vs_ceiling.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, (ds, e) in zip(axs, CELLS):
        for m in methods:
            s = SUM[(SUM.dataset == ds) & (SUM.eps == e) & (SUM.method == m)].iloc[0]
            x = s.eps_del if np.isfinite(s.eps_del) else 3.2 * e
            ax.errorbar(x, s.churn_multiset, yerr=2 * s.churn_multiset_se, fmt="o", ms=7, color=MCOL[m], label=m, capsize=2)
            if not np.isfinite(s.eps_del):
                ax.annotate("eps=inf", (x, s.churn_multiset), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_title(f"{ds}, eps={e:g}"); ax.set_xlabel("realised eps of the deleted person")
    axs[0].set_ylabel("churn (multiset)"); axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle("(b) Churn vs privacy of the deleted person on real MST", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_b_churn_vs_eps.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    w = 0.38
    for ax, (ds, e) in zip(axs, CELLS):
        s = SUM[(SUM.dataset == ds) & (SUM.eps == e)].set_index("method").loc[MORDER]
        xx = np.arange(len(MORDER))
        ax.bar(xx - w / 2 - 0.01, s.pick_rem1, w, color=PAL[0], label="one release", yerr=2 * s.pick_rem1_se)
        ax.bar(xx + w / 2 + 0.01, s.pick_rem2, w, color=PAL[1], label="two releases", yerr=2 * s.pick_rem2_se)
        ax.set_xticks(xx); ax.set_xticklabels(MORDER, rotation=35, fontsize=7); ax.set_ylim(0.45, 0.8)
        ax.set_title(f"{ds}, eps={e:g}")
    axs[0].set_ylabel("A-REM pick rate"); axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle("(c) The remaining person's leak: one release vs two", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_c_arem.png"), dpi=150); plt.close(fig)

    strats = list(dict.fromkeys(ST.strategy))
    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    for j, e in enumerate((1.0, 4.0)):
        ax = axs[0, j]
        for i, sname in enumerate(strats):
            s = SU[(SU.eps == e) & (SU.strategy == sname)].groupby("requests_done").cum_churn_vs_original.mean()
            ax.plot(s.index, s.values, color=PAL[i], lw=2, marker="o" if len(s) <= 10 else None, ms=4, label=sname)
        ax.set_title(f"cumulative churn vs original, eps={e:g}"); ax.set_xlabel("requests served"); ax.set_ylim(0, 1)
        ax = axs[1, j]
        s = STs[STs.eps == e].set_index("strategy").loc[strats]
        xx = np.arange(len(strats))
        ax.bar(xx - 0.3, s.eps_rem, 0.19, color=PAL[0], label="remaining, realised")
        ax.bar(xx - 0.1, s.eps_rem_worst, 0.19, color=PAL[2], label="remaining, guaranteed")
        ax.bar(xx + 0.1, s.eps_del_max, 0.19, color=PAL[1], label="worst deleted, realised")
        ax.bar(xx + 0.3, s.eps_del_worst, 0.19, color=PAL[3], label="worst deleted, guaranteed")
        ax.set_yscale("log"); ax.set_xticks(xx); ax.set_xticklabels([x.split(" ", 1)[0] for x in strats])
        ax.set_ylabel("eps after 100 requests (log)")
    axs[0, 0].legend(frameon=False, fontsize=7); axs[1, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("(d) Streams on MST-Gauss (5 seeds)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_d_streams.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, e in enumerate((1.0, 4.0)):
        g = v2reg[v2reg.eps == e].groupby(["n", "method"]).churn_multiset.mean().unstack()
        ratio = g["REGEN"] / g["OURS-1"]
        ax.plot(ratio.index, ratio.values, "o-", color=PAL[i], lw=2, label=f"adult subsets (v2), eps={e:g}")
        l_ = Ls[Ls.eps == e].set_index("method").churn_multiset
        ax.plot([L.n.iloc[0]], [l_["REGEN"] / l_["OURS-1"]], "D", ms=9, color=PAL[i], markeredgecolor="#191919",
                label=f"{L.dataset.iloc[0]} (v3, d={L.d.iloc[0]}), eps={e:g}")
    ax.axhline(2.5, color="#666666", ls="--", lw=1)
    ax.set_xscale("log"); ax.set_xlabel("n (training rows)"); ax.set_ylabel("churn ratio REGEN / OURS-1")
    ax.set_title("(e) Regime map on MST-Gauss, with the large table"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e_regime.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (met, mar) in zip(axs, (("tstr_acc", 0.01), ("marg_tv", 0.005))):
        s = T[T.metric == met].reset_index(drop=True)
        for i, r in s.iterrows():
            col = MCOL[r.comparison.split(" ")[0]]
            ax.plot([r.ci90_lo, r.ci90_hi], [i, i], color=col, lw=2.5, solid_capstyle="round")
            ax.plot(r.mean_diff, i, "o", color=col, ms=5)
        ax.axvspan(-mar, mar, color="#e6e6e6", zorder=0)
        ax.axvline(0, color="#666666", lw=0.8)
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels([f"{r.comparison.split(' ')[0]} {r.dataset[:5]} e{r.eps:g}" + ("" if r.gated else " (info)")
                            for _, r in s.iterrows()], fontsize=7)
        ax.set_title(f"{met}: 90% CI of per-seed difference vs REGEN (margin +-{mar})")
    fig.suptitle("(f) TOST equivalence, 10 seeds (grey band = margin)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_f_tost.png"), dpi=150); plt.close(fig)

    # ---------------- integrity
    after = os.path.join(OUT, "hashes_after.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "v3_hashes.py"), after], check=True,
                   capture_output=True)
    hb, ha = json.load(open(os.path.join(OUT, "hashes_before.json"))), json.load(open(after))
    same = {k: hb[k] == ha[k] for k in ("pilot_v1", "pilot_v2", "code")}
    same["data_original_files"] = all(ha["data"].get(f) == h for f, h in hb["data"].items())
    tp = os.path.join(ROOT, "third_party", "private-pgm")
    head = subprocess.run(["git", "-C", tp, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", tp, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    tpf = {}
    for sub in ("src/mbi", "mechanisms"):
        for f in sorted(os.listdir(os.path.join(tp, sub))):
            p = os.path.join(tp, sub, f)
            if os.path.isfile(p) and f.endswith(".py"):
                tpf[f"{sub}/{f}"] = sha(p)
    json.dump(dict(repo="https://github.com/ryan112358/private-pgm", commit=head, worktree_clean=not dirty,
                   files=tpf), open(os.path.join(OUT, "third_party_hashes.json"), "w"), indent=1)
    meta3 = json.load(open(os.path.join(ROOT, "data", "raw", "datasets_v3.json")))

    # ---------------- README
    def md(df, fl=3):
        return df.to_markdown(index=False, floatfmt=f".{fl}f") if hasattr(df, "to_markdown") else df.to_string(index=False)

    try:
        import tabulate  # noqa: F401
    except ImportError:
        def md(df, fl=3):  # noqa: F811
            d = df.copy()
            for c in d.columns:
                if d[c].dtype.kind == "f":
                    d[c] = d[c].map(lambda v: f"{v:.{fl}f}")
            h = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
            return h + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values)
    sm = meta["stage_min"]
    t_main = SUM[["dataset", "eps", "method", "churn_multiset", "frac_edges_shared", "pick_syn_best", "pick_marg_w",
                  "ceil_marg_w", "pick_rem1", "pick_rem2", "ceil_rem2", "tstr_acc", "marg_tv", "eps_del", "eps_rem"]]
    lines = [
        "# dpdel PILOT v3 — real MST, TOST utility, remaining-person cost, multi-seed streams", "",
        f"Command: `python experiments/run_pilot_v3.py` (report: `python experiments/report_v3.py`). "
        f"Interpreter {meta['interpreter']} (Python {meta['python']}), priority {meta['priority']}, threads 1, "
        f"no multiprocessing, no GPU. Total {meta['total_min']:.2f} min.", "",
        "## Decision", "", md(D), "",
        "## Minutes per stage", "", md(pd.DataFrame([dict(stage=k, minutes=v) for k, v in sm.items()]), 2), "",
        "Reductions: " + ("; ".join(meta["reductions"]) if meta["reductions"] else "none"), "",
        f"Stage 1 analysis uses trials < {meta['flags']['s1_trials']} and methods {methods}; {excluded} rows run "
        "before the reductions took effect (adult eps=1 seed 0: trials 6-7 and OURS-lam*) are kept in runs_mst.csv "
        "but excluded so that every seed has the same design.", "",
        "Tests: " + "; ".join(f"{t['checkpoint']}: {t['result'].strip()}" for t in meta["tests"]), "",
        "## Integrity", "",
        f"- results/pilot_v1 byte-identical before/after: **{same['pilot_v1']}** ({len(hb['pilot_v1'])} files)",
        f"- results/pilot_v2 byte-identical before/after: **{same['pilot_v2']}** ({len(hb['pilot_v2'])} files)",
        f"- v1/v2 code ({len(hb['code'])} files) unchanged: **{same['code']}**; original data files unchanged: "
        f"**{same['data_original_files']}**",
        "- full hash lists: `hashes_before.json`, `hashes_after.json` (SHA-256)", "",
        "| file | sha256 (before = after) |", "|---|---|"]
    for grp in ("pilot_v1", "pilot_v2"):
        for f, h in hb[grp].items():
            lines.append(f"| {f} | {h}{'' if ha[grp].get(f) == h else ' **CHANGED -> ' + str(ha[grp].get(f)) + '**'} |")
    lines += ["", "### Data", ""]
    for f, h in ha["data"].items():
        lines.append(f"- {f}: {h}")
    k3 = list(meta3)[0]
    m3 = meta3[k3]
    lines += [f"- Stage 4 download: OpenML `{m3['openml_name']}` id {m3['data_id']} version {m3['version']} "
              f"(queried by name \"{m3['query_name']}\"), {m3['url']}, shape {m3['shape']}, md5 {m3['md5_checksum']}, "
              f"csv sha256 {m3['sha256']}. Dropped id-like column(s): {meta['large']['dropped']} (V25 = instance weight, "
              f"123,232 distinct values). Target V42. Encoded as adult (numeric -> 8 bins, categorical > 16 levels -> "
              f"15 + OTHER); train n = {meta['large']['n']}, d = {meta['large']['d']}.", "",
              "### Third party", "",
              f"- Private-PGM cloned from https://github.com/ryan112358/private-pgm into third_party/private-pgm, checked out "
              f"at **{head}** (2024-11-09, \"add doctests to continuous integration config\"), the parent of 395885b "
              f"(\"refactor using JAX instead of numpy as the backend\"). Not installed; imported from its src/ via sys.path. "
              f"Tracked files unmodified (git status, ignoring the untracked __pycache__): {not dirty}. mbi needs numpy, scipy, pandas, networkx 3.6.1 and attrs 25.4.0 — all "
              f"already in the interpreter (pure-Python networkx/attrs), so no wheel was downloaded. File SHA-256s in "
              f"`third_party_hashes.json` ({len(tpf)} files).", "",
              "## Deviations from the reference mechanisms", "",
              "- **Calibration**: replace-one zCDP throughout (as in v1/v2; per-table Delta^2 = 2, EM score sensitivity 2), "
              "so the attack ceiling Phi(sqrt(rho/2)) is the exact optimal target-vs-decoy win rate. The reference "
              "uses add/remove; for the same nominal eps our noise is sqrt(2) larger. eps <-> rho uses the v1 conversion "
              "eps = rho + 2 sqrt(rho ln(1/delta)), delta = 1e-5 (reference: cdp2adp).",
              "- **Domain compression disabled**: shared tables must keep one cell layout across releases for "
              "element-wise noise refresh; attributes are already capped at 16 values.",
              "- **Selection's independence model** computed exactly (simplex projection = optimum of the reference's "
              "1000-iteration 1-way PGM fit; test `test_indep_model_matches_pgm_fit`). Kruskal/union-find written in dpdel.",
              f"- **Estimation**: Private-PGM mirror descent (reference engine) with a fixed {meta['flags']['iters']} "
              "iterations (reference 5000), zero init, for every fit including SUBTRACT (warm start allowed but not used: "
              "with an unconverged fit, extra warm iterations add drift unrelated to the deleted record). One fit costs "
              "~4.6 s on adult; 1000 iterations would be ~15 s (max clique TV to a 4000-iteration fit: 300 it 0.027, "
              "1000 it 0.005).",
              "- **Sampling**: i.i.d. ancestral sampling from the fitted junction tree (reference rounds counts), required "
              "for exact row probabilities and the maximal coupling; log p = sum log mu_clique - sum log mu_separator "
              "(brute-force tested).",
              "- **OURS-1 shares REGEN's fit** in Stage 1: both measure with the same rng seed; the runner asserts the "
              "measurements are identical and reuses the fitted model (test 2 shows independent fits agree to 1e-8). "
              "Utility TOST of OURS-1 vs REGEN therefore compares coupled vs fresh sampling from the same model.",
              "- **AIM**: hdmm.matrix.Identity replaced by scipy.sparse.eye; 2-way workload, weight 1; reference rounds "
              "16 d, max_iters 1000, max_model_size 80.",
              "- **Forecast** taken after the first seed of the first Stage-1 cell (earlier than the brief's first cell, "
              "to leave room for the ladder), and re-printed after the first full cell.", "",
              "## Stage 1 + 2 summary (seed-clustered means)", "", md(t_main), "",
              "## TOST (per-seed differences, df = 9; margins TSTR 0.01, marginal TV 0.005)", "",
              md(T[["dataset", "eps", "comparison", "metric", "mean_diff", "ci90_lo", "ci90_hi", "equivalent", "gated"]], 4),
              "", "## Accounting: realised vs guaranteed (Stage 2, 1000 trials per cell; units of rho)", "",
              md(acc_t[["dataset", "eps", "method", "rem_over_rho_mean", "rem_over_rho_worst", "del_over_rho_mean",
                        "del_over_rho_worst", "eps_rem_mean", "eps_rem_worst", "eps_del_mean", "eps_del_worst"]]), "",
              "## Streams (Stage 3, MST-Gauss, adult, 5 seeds)", "", md(STs), "",
              "## Large table (Stage 4, MST-Gauss)", "", md(Ls), "",
              f"lambda* = 3 - sqrt(7) = {meta['lambda_star']:.6f} (numeric minimax "
              f"{meta['notes'][0]['lambda_star_numeric']:.6f}); minimax of the guaranteed worst cases = (4 - sqrt(10))/3 = "
              f"{meta['notes'][0]['lambda_guaranteed']:.6f} (= the brief's 0.28 for stream (iv)).", ""]
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(lines))

    # ---------------- print
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 400)
    print("\n=== Stage 1 + 2 summary ===")
    print(t_main.round(3).to_string(index=False))
    print("\n=== TOST ===")
    print(T[["dataset", "eps", "comparison", "metric", "mean_diff", "ci90_lo", "ci90_hi", "equivalent"]].round(4).to_string(index=False))
    print("\n=== Accounting (units of rho) ===")
    print(acc_t[["dataset", "eps", "method", "rem_over_rho_mean", "rem_over_rho_worst", "del_over_rho_mean",
                 "del_over_rho_worst"]].round(3).to_string(index=False))
    print("\n=== Streams ===")
    print(STs.round(3).to_string(index=False))
    print("\n=== Large table ===")
    print(Ls.round(4).to_string(index=False))
    print("\n=== Integrity ===", same, "third_party", head[:10], "clean", not dirty)
    print("\n=== decision.csv ===")
    print(D.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "pilot_v3"))
