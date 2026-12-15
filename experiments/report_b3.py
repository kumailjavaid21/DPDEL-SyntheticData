"""Campaign block 3 report. Usage: python experiments/report_b3.py [OUT]"""
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dpdel import b3  # noqa: E402

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MC = {"REGEN": PAL[0], "SUBTRACT": PAL[1], "OURS-1": PAL[2], "OURS-lam*PB": PAL[3], "OURS-lam*": PAL[3]}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#666666"})
sm, ci_t = b3.seed_means, b3.ci_t
DSO = ["adult", "bank-marketing", "electricity", "census-income", "mushroom"]


def main(OUT):
    meta = json.load(open(os.path.join(OUT, "run_meta.json")))
    PB = pd.read_csv(os.path.join(OUT, "pb_trials.csv"))
    MU = pd.read_csv(os.path.join(OUT, "mushroom_mst.csv"))
    T6 = pd.read_csv(os.path.join(OUT, "t6_targets.csv"))
    ST = pd.read_csv(os.path.join(OUT, "stream.csv"))
    SU = pd.read_csv(os.path.join(OUT, "stream_updates.csv"))
    N3 = pd.read_csv(os.path.join(OUT, "main10_new_trials.csv"))
    B2M = pd.read_csv(os.path.join(ROOT, "results", "campaign_b2", "main_trials.csv")).assign(source="block2")  # read only
    B2F = pd.read_csv(os.path.join(ROOT, "results", "campaign_b2", "frontier.csv")).assign(source="block2")
    B1T = pd.read_csv(os.path.join(ROOT, "results", "campaign_b1", "rows_targets.csv"))
    fnew = os.path.join(OUT, "frontier_new.csv")
    FN = pd.read_csv(fnew) if os.path.exists(fnew) else None
    S, TT = [], []

    def add(section, metric, mean, lo=np.nan, hi=np.nan, k=np.nan, dataset="", eps=np.nan, method="", note=""):
        S.append(dict(section=section, dataset=dataset, eps=eps, method=method, metric=metric, value=mean, ci90_lo=lo,
                      ci90_hi=hi, k=k, note=note))

    def tost_rows(df, section, ds, e, comp, ref="REGEN"):
        out = {}
        for met, mar in (("marg_tv", 0.005), ("tstr_acc", 0.01)):
            d = (sm(df, dict(method=comp), met) - sm(df, dict(method=ref), met)).dropna()
            r = b3.tost_label(d.values, mar)
            TT.append(dict(section=section, dataset=ds, eps=e, comparison=f"{comp} - {ref}", metric=met,
                           primary=met == "marg_tv", **r))
            out[met] = r["label"]
        return out

    # ---------------- B3-1 PrivBayes
    pbs = []
    for ds in DSO:
        for e in (1.0, 4.0):
            q = PB[(PB.dataset == ds) & (PB.eps == e)]
            if q.empty:
                continue
            reg = sm(q, dict(method="REGEN"), "churn_multiset")
            row = dict(dataset=ds, eps=e, seeds=len(reg), regen_churn=reg.mean())
            for comp in ("OURS-1", "OURS-lam*PB"):
                o = sm(q, dict(method=comp), "churn_multiset")
                r, lo, hi, k = b3.ratio_boot(reg.values, o.loc[reg.index].values)
                lab = tost_rows(q, "PrivBayes", ds, e, comp)
                row.update({f"{comp}_churn": o.mean(), f"ratio_{comp}": r, f"ratio_{comp}_lo": lo, f"ratio_{comp}_hi": hi,
                            f"tost_mtv_{comp}": lab["marg_tv"], f"tost_tstr_{comp}": lab["tstr_acc"]})
                add("B3-1 PrivBayes", f"churn ratio REGEN/{comp}", r, lo, hi, k, ds, e,
                    note=f"REGEN {reg.mean():.3f} vs {o.mean():.3f}; TOST mTV {lab['marg_tv']}, TSTR {lab['tstr_acc']}")
            for att in ("pick_syn1", "pick_syn2", "pick_marg_w"):
                m, se, lo, hi, k = ci_t(sm(q, dict(method="SUBTRACT"), att))
                row[f"SUBTRACT_{att}"] = m
                add("B3-1 PrivBayes", f"pitfall SUBTRACT {att}", m, lo, hi, k, ds, e)
            row["frac_shared_ours1"] = q[q.method == "OURS-1"].frac_shared.mean()
            row["frac_shared_lamPB"] = q[q.method == "OURS-lam*PB"].frac_shared.mean()
            row["tstr_regen"] = sm(q, dict(method="REGEN"), "tstr_acc").mean()
            row["marg_tv_regen"] = sm(q, dict(method="REGEN"), "marg_tv").mean()
            row["sample_sec_regen"] = q[q.method == "REGEN"].sample_couple_sec.median()
            row["couple_sec_ours1"] = q[q.method == "OURS-1"].sample_couple_sec.median()
            row["select_sec"] = q[q.method == "REGEN"].select_sec.median()
            row["rho_del_u_lamPB"] = q[q.method == "OURS-lam*PB"].rho_del_u.mean()
            row["rho_rem_u_lamPB"] = q[q.method == "OURS-lam*PB"].rho_rem_u.mean()
            pbs.append(row)
    PBS = pd.DataFrame(pbs)
    PBS.to_csv(os.path.join(OUT, "pb_summary.csv"), index=False)
    snd = []
    for ds in DSO:
        for e in (1.0, 4.0):
            q = PB[(PB.dataset == ds) & (PB.eps == e)]
            for mth in q.method.unique():
                for att, cr, cg in (("pick_syn1", "ceil_del_rig", "ceil_del_gauss"), ("pick_syn2", "ceil_del_rig", "ceil_del_gauss"),
                                    ("pick_marg_w", "ceil_del_rig", "ceil_del_gauss"), ("pick_rem1", "ceil_rem1_rig", "ceil_rem1_gauss"),
                                    ("pick_rem2", "ceil_rem2_rig", "ceil_rem2_gauss")):
                    z = q[q.method == mth]
                    m, se, lo, hi, k = ci_t(sm(z, {}, att))
                    snd.append(dict(synth="PrivBayes", dataset=ds, eps=e, method=mth, attack=att, pick=m, se=se,
                                    ceil_rig=z[cr].mean(), ceil_gauss=z[cg].mean(), sound=bool(m <= z[cr].mean() + 2 * se),
                                    above_gauss=bool(m > z[cg].mean())))
    for e in (1.0, 4.0):
        q = MU[MU.eps == e]
        for mth in q.method.unique():
            for att in ("pick_syn1", "pick_syn2", "pick_marg_w"):
                z = q[q.method == mth]
                m, se, lo, hi, k = ci_t(sm(z, {}, att))
                snd.append(dict(synth="real MST", dataset="mushroom", eps=e, method=mth, attack=att, pick=m, se=se,
                                ceil_rig=z.ceil_del_rig.mean(), ceil_gauss=z.ceil_del_gauss.mean(),
                                sound=bool(m <= z.ceil_del_rig.mean() + 2 * se), above_gauss=bool(m > z.ceil_del_gauss.mean())))
    SN = pd.DataFrame(snd)
    SN.to_csv(os.path.join(OUT, "soundness.csv"), index=False)
    for syn in SN.synth.unique():
        z = SN[SN.synth == syn]
        add("B3-1/2 soundness", f"{syn}: cases pick <= rigorous + 2SE", int(z.sound.sum()), k=len(z))
        add("B3-1/2 soundness", f"{syn}: cases pick > Gaussian reference", int(z.above_gauss.sum()), k=len(z),
            note="; ".join(f"{r.dataset} e{r.eps:g} {r.method} {r.attack} {r.pick:.3f}>{r.ceil_gauss:.3f}"
                           for _, r in z[z.above_gauss].iterrows()))
    PB["gain"] = PB.pick_rem2 - PB.pick_rem1
    for ds in DSO:
        q = PB[(PB.dataset == ds) & (PB.eps == 4.0)]
        g0 = sm(q, dict(method="REGEN"), "gain")
        m, se, lo, hi, k = ci_t(g0)
        add("B3-1 PrivBayes A-REM", "REGEN gain two-vs-one release, eps=4", m, lo, hi, k, ds, 4.0, "REGEN")
        g1 = sm(q, dict(method="OURS-lam*PB"), "gain")
        m, se, lo, hi, k = ci_t(g1)
        add("B3-1 PrivBayes A-REM", "OURS-lam*PB gain, eps=4", m, lo, hi, k, ds, 4.0, "OURS-lam*PB")
        m, se, lo, hi, k = ci_t((g0 - g1).dropna())
        add("B3-1 PrivBayes A-REM", "reduction of REGEN's gain by OURS-lam*PB", m, lo, hi, k, ds, 4.0, "OURS-lam*PB")

    # ---------------- B3-2 mushroom real MST
    for e in (1.0, 4.0):
        q = MU[MU.eps == e]
        reg, o = sm(q, dict(method="REGEN"), "churn_multiset"), sm(q, dict(method="OURS-1"), "churn_multiset")
        r, lo, hi, k = b3.ratio_boot(reg.values, o.values)
        lab = tost_rows(q, "mushroom real MST", "mushroom", e, "OURS-1")
        add("B3-2 mushroom MST", "churn ratio REGEN/OURS-1", r, lo, hi, k, "mushroom", e,
            note=f"REGEN {reg.mean():.3f} vs OURS-1 {o.mean():.3f}; TOST mTV {lab['marg_tv']}, TSTR {lab['tstr_acc']}; "
                 f"edges shared {q[q.method == 'OURS-1'].frac_edges_shared.mean():.3f}; fit {q[q.method == 'REGEN'].fit_sec.median():.1f}s")
        for att in ("pick_syn1", "pick_syn2", "pick_marg_w"):
            m, se, lo2, hi2, kk = ci_t(sm(q, dict(method="SUBTRACT"), att))
            add("B3-2 mushroom MST", f"pitfall SUBTRACT {att}", m, lo2, hi2, kk, "mushroom", e)

    # ---------------- B3-3 T6
    t6, ntr = [], int(T6.groupby("seed").trial.nunique().min())
    B1a = B1T[(B1T.dataset == "adult") & (B1T.eps == 4.0) & (B1T.trial < ntr)]
    for comp in ("OURS-1", "OURS-lam*"):
        diffs = []
        for att, nm in (("pick_syn1", "A-SYN score 1"), ("pick_syn2", "A-SYN score 2"), ("pick_adrop", "A-DROP-P")):
            d = (sm(T6, dict(method=comp), att) - sm(T6, dict(method="REGEN"), att)).dropna()
            diffs.append(d)
            m, se, lo, hi, k = ci_t(d)
            b1c = "OURS-1" if comp == "OURS-1" else "OURS-0.5"
            db = (sm(B1a, dict(method=b1c), att) - sm(B1a, dict(method="REGEN"), att)).dropna()
            mb, seb, lob, hib, kb = ci_t(db)
            t6.append(dict(comparison=f"{comp} - REGEN", attack=nm, mean_diff=m, se=se, ci90_lo=lo, ci90_hi=hi, df=k - 1,
                           label=b3.leak_label(lo, hi), block1_comparison=f"{b1c} - REGEN (MD-300, same seeds/trials/decoys)",
                           block1_mean=mb, block1_lo=lob, block1_hi=hib, block1_label=b3.leak_label(lob, hib)))
        pooled = pd.concat(diffs, axis=1).mean(axis=1)
        m, se, lo, hi, k = ci_t(pooled)
        t6.append(dict(comparison=f"{comp} - REGEN", attack="pooled (mean of 3)", mean_diff=m, se=se, ci90_lo=lo, ci90_hi=hi,
                       df=k - 1, label=b3.leak_label(lo, hi)))
    T6T = pd.DataFrame(t6)
    T6T.to_csv(os.path.join(OUT, "t6_table.csv"), index=False)
    for _, r in T6T.iterrows():
        add("B3-3 T6 (adult eps=4, RDA-1000)", f"{r.comparison} {r.attack}", r.mean_diff, r.ci90_lo, r.ci90_hi, r.df + 1,
            "adult", 4.0, note=r.label + (f"; block 1 MD-300: {r.block1_mean:+.4f} [{r.block1_lo:+.4f},{r.block1_hi:+.4f}] {r.block1_label}"
                                          if isinstance(r.get("block1_label"), str) else ""))
    for mth in ("REGEN", "OURS-1", "OURS-lam*"):
        for att in ("pick_syn1", "pick_syn2", "pick_adrop"):
            m, se, lo, hi, k = ci_t(sm(T6, dict(method=mth), att))
            add("B3-3 T6 absolute picks", att, m, lo, hi, k, "adult", 4.0, mth,
                f"ceil rig {T6[T6.method == mth].ceil_rigorous.mean():.3f}, gauss {T6[T6.method == mth].ceil_gauss.mean():.3f}")

    # ---------------- B3-4 main table at 10 seeds
    keep = ["dataset", "eps", "seed", "trial", "method", "n", "d", "churn_multiset", "churn_aligned", "edges_shared",
            "frac_edges_shared", "tstr_acc", "marg_tv", "fit_sec", "couple_sec", "source"]
    M10 = pd.concat([B2M[keep], N3[keep]], ignore_index=True)
    M10.to_csv(os.path.join(OUT, "main10_trials.csv"), index=False)
    mt = []
    for ds in ["adult", "bank-marketing", "electricity", "census-income"]:
        for e in (1.0, 4.0):
            q = M10[(M10.dataset == ds) & (M10.eps == e)]
            reg, o = sm(q, dict(method="REGEN"), "churn_multiset"), sm(q, dict(method="OURS-1"), "churn_multiset")
            r, lo, hi, k = b3.ratio_boot(reg.values, o.loc[reg.index].values)
            lab = tost_rows(q, "main table 10 seeds", ds, e, "OURS-1")
            per_seed_ratio = (reg / o).mean()
            mt.append(dict(dataset=ds, eps=e, seeds=k, trials=len(q) // 2, regen_churn=reg.mean(), ours1_churn=o.mean(),
                           ratio=r, ratio_ci90_lo=lo, ratio_ci90_hi=hi, mean_of_per_seed_ratios=per_seed_ratio,
                           tost_marg_tv=lab["marg_tv"], tost_tstr=lab["tstr_acc"],
                           marg_tv_regen=sm(q, dict(method="REGEN"), "marg_tv").mean(),
                           tstr_regen=sm(q, dict(method="REGEN"), "tstr_acc").mean(),
                           frac_edges_shared=q[q.method == "REGEN"].frac_edges_shared.mean(),
                           median_fit_sec=q[q.method == "REGEN"].fit_sec.median(),
                           ours1_churn_min_seed=o.min(), ours1_churn_max_seed=o.max()))
            add("B3-4 main table (10 seeds)", "churn ratio REGEN/OURS-1 (ratio of means)", r, lo, hi, k, ds, e,
                note=f"REGEN {reg.mean():.3f}, OURS-1 {o.mean():.3f}; TOST mTV {lab['marg_tv']}, TSTR {lab['tstr_acc']}")
    MT = pd.DataFrame(mt)
    MT.to_csv(os.path.join(OUT, "main10_table.csv"), index=False)

    # ---------------- B3-5 stream
    for _, r in ST.iterrows():
        add("B3-5 stream (adult, real MST)", r.strategy, r.cum_churn, k=r.updates, eps=r.eps,
            note=f"mean update churn {r.mean_update_churn:.3f}; eps worst remaining {r.eps_rem:.2f} (guar {r.eps_rem_worst:.2f}); "
                 f"eps worst deleted {r.eps_del_max:.2f} (guar {r.eps_del_worst:.2f})")

    # ---------------- B3-6 frontier
    if FN is not None:
        F4 = pd.concat([B2F.assign(source="block2"), FN], ignore_index=True)
    else:
        F4 = B2F.assign(source="block2")
    F4.to_csv(os.path.join(OUT, "frontier4.csv"), index=False)
    F4["worst_real_u"] = np.maximum(F4.rho_del_u, F4.rho_rem_u)
    F4["worst_guar_u"] = np.maximum(F4.rho_del_worst_u, F4.rho_rem_worst_u)
    fr = []
    for e in sorted(F4.eps.unique()):
        q = F4[F4.eps == e]
        o1 = sm(q, dict(method="OURS-1"), "churn_multiset")
        for lab in q.method.unique():
            z = sm(q, dict(method=lab), "churn_multiset")
            r, lo, hi, k = b3.ratio_boot(z.values, o1.loc[z.index].values)
            w = q[q.method == lab]
            fr.append(dict(eps=e, method=lab, lam=w.lam.iloc[0], seeds=k, churn=z.mean(), churn_vs_ours1=r, lo=lo, hi=hi,
                           worst_real_u=w.worst_real_u.mean(), worst_real_u_max=w.worst_real_u.max(), worst_guar_u=w.worst_guar_u.mean()))
            add("B3-6 frontier (" + ("4 seeds" if FN is not None else "2 seeds, Stage 6 dropped") + ")", f"{lab}: churn / OURS-1 churn", r, lo, hi, k, "adult", e, lab,
                f"churn {z.mean():.3f}; worst-person rho realised {w.worst_real_u.mean():.3f}, guaranteed {w.worst_guar_u.mean():.3f}")
    FR = pd.DataFrame(fr)
    FR.to_csv(os.path.join(OUT, "frontier4_summary.csv"), index=False)
    TTd = pd.DataFrame(TT)
    TTd.to_csv(os.path.join(OUT, "tost.csv"), index=False)
    for sec in TTd.section.unique():
        z = TTd[TTd.section == sec]
        for met in ("marg_tv", "tstr_acc"):
            zz = z[z.metric == met]
            add("TOST counts", f"{sec} {met}", int((zz.label == "equivalent").sum()), k=len(zz),
                note=", ".join(f"{k_}:{v}" for k_, v in zz.label.value_counts().items()))
    SM = pd.DataFrame(S)
    SM.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    # ---------------- figures
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, e in zip(axs, (1.0, 4.0)):
        labs, x = [], 0
        for ds in DSO:
            p = PBS[(PBS.dataset == ds) & (PBS.eps == e)]
            if p.empty:
                continue
            p = p.iloc[0]
            ax.bar(x, p.regen_churn, 0.16, color=PAL[0], label="PB REGEN" if x == 0 else None)
            ax.bar(x + 0.17, p["OURS-1_churn"], 0.16, color=PAL[2], label="PB OURS-1" if x == 0 else None)
            ax.bar(x + 0.34, p["OURS-lam*PB_churn"], 0.16, color=PAL[3], label="PB OURS-lam*PB" if x == 0 else None)
            if ds == "mushroom":
                q = MU[MU.eps == e]
                rr, oo = sm(q, dict(method="REGEN"), "churn_multiset").mean(), sm(q, dict(method="OURS-1"), "churn_multiset").mean()
            else:
                m = MT[(MT.dataset == ds) & (MT.eps == e)].iloc[0]
                rr, oo = m.regen_churn, m.ours1_churn
            ax.bar(x + 0.55, rr, 0.16, color=PAL[0], alpha=0.45, hatch="//", label="MST REGEN" if x == 0 else None)
            ax.bar(x + 0.72, oo, 0.16, color=PAL[2], alpha=0.45, hatch="//", label="MST OURS-1" if x == 0 else None)
            labs.append((x + 0.36, ds[:11]))
            x += 1
        ax.set_xticks([l[0] for l in labs]); ax.set_xticklabels([l[1] for l in labs], fontsize=8)
        ax.set_title(f"eps={e:g}"); ax.set_ylim(0, 1.05)
    axs[0].set_ylabel("churn (multiset)"); axs[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("(a) PrivBayes churn (solid) next to real MST (hatched)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_a_pb_vs_mst.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    z = T6T[T6T.attack != "pooled (mean of 3)"].reset_index(drop=True)
    for i, r in z.iterrows():
        ax.plot([r.block1_lo, r.block1_hi], [i + 0.15, i + 0.15], color="#9c9c9c", lw=2.5, solid_capstyle="round",
                label="block 1, MD-300 (OURS-0.5 for the lam row)" if i == 0 else None)
        ax.plot(r.block1_mean, i + 0.15, "o", color="#9c9c9c", ms=4)
        ax.plot([r.ci90_lo, r.ci90_hi], [i - 0.15, i - 0.15], color=MC[r.comparison.split(" ")[0]], lw=2.5,
                solid_capstyle="round", label="block 3, RDA-1000" if i == 0 else None)
        ax.plot(r.mean_diff, i - 0.15, "o", color=MC[r.comparison.split(" ")[0]], ms=4)
    ax.axvspan(-0.05, 0.05, color="#e6e6e6", zorder=0); ax.axvline(0, color="#666666", lw=0.8)
    ax.set_yticks(range(len(z))); ax.set_yticklabels([f"{r.comparison} | {r.attack}" for _, r in z.iterrows()], fontsize=7)
    ax.set_xlabel("pick-rate difference vs REGEN (90% CI; grey band +-0.05)"); ax.legend(frameon=False, fontsize=7)
    ax.set_title("(b) T6 rows-only leak, adult eps=4: 300 vs 1000 iterations")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_b_t6.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (_, r) in enumerate(MT.iterrows()):
        ax.errorbar(i, r.ratio, yerr=[[r.ratio - r.ratio_ci90_lo], [r.ratio_ci90_hi - r.ratio]], fmt="o", color=PAL[0] if r.eps == 1 else PAL[1],
                    ms=7, capsize=3, label=(f"eps={r.eps:g}" if i < 2 else None))
    ax.set_xticks(range(len(MT))); ax.set_xticklabels([f"{r.dataset[:11]}\ne{r.eps:g}\n({r.seeds} seeds)" for _, r in MT.iterrows()], fontsize=7)
    ax.set_ylabel("REGEN / OURS-1 churn (ratio of means, 90% bootstrap CI)"); ax.axhline(1, color="#666666", lw=0.8)
    ax.legend(frameon=False, fontsize=8); ax.set_title(f"(c) Main table at 10 seeds (electricity {int(MT[MT.dataset == 'electricity'].seeds.max())}), real MST RDA-1000")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_c_main10.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    strats = list(dict.fromkeys(ST.strategy))
    for j, e in enumerate((1.0, 4.0)):
        ax = axs[0, j]
        for i, s in enumerate(strats):
            q = SU[(SU.eps == e) & (SU.strategy == s)]
            ax.plot(q.requests_done, q.cum_churn, "o-" if len(q) <= 3 else "-", color=PAL[i], lw=2, ms=5, label=s)
        ax.set_ylim(0, 1.02); ax.set_title(f"cumulative churn vs original, eps={e:g}"); ax.set_xlabel("requests served")
        ax = axs[1, j]
        q = ST[ST.eps == e].set_index("strategy").loc[strats]
        xx = np.arange(len(strats))
        ax.bar(xx - 0.3, q.eps_rem, 0.19, color=PAL[0], label="remaining, realised")
        ax.bar(xx - 0.1, q.eps_rem_worst, 0.19, color=PAL[2], label="remaining, guaranteed")
        ax.bar(xx + 0.1, q.eps_del_max, 0.19, color=PAL[1], label="worst deleted, realised")
        ax.bar(xx + 0.3, q.eps_del_worst, 0.19, color=PAL[3], label="worst deleted, guaranteed")
        ax.set_xticks(xx); ax.set_xticklabels([s.split(" ")[0] for s in strats]); ax.set_ylabel("eps after 30 requests")
    axs[0, 0].legend(frameon=False, fontsize=7); axs[1, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("(d) One real-MST stream (adult, seed 0, RDA-1000)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_d_stream.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for ax, e in zip(axs, (1.0, 4.0)):
        q = FR[(FR.eps == e) & (FR.method != "REGEN")].sort_values("lam")
        ax.plot(q.worst_real_u, q.churn, "o-", color=PAL[2], lw=2, label="realised")
        ax.plot(q.worst_guar_u, q.churn, "s--", color=PAL[3], lw=2, label="guaranteed")
        for _, r in q.iterrows():
            ax.annotate(f"lam={r.lam:.3g}", (r.worst_guar_u, r.churn), textcoords="offset points", xytext=(5, 3), fontsize=7)
        g = FR[(FR.eps == e) & (FR.method == "REGEN")].iloc[0]
        ax.plot(g.worst_real_u, g.churn, "D", color=PAL[0], ms=8, label="REGEN")
        ax.set_xlabel("worst-person rho / rho"); ax.set_ylabel("churn"); ax.set_title(f"adult, eps={e:g} ({int(q.seeds.max())} seeds)")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("(e) lambda frontier" + (" at 4 seeds" if FN is not None else " (Stage 6 dropped by the ladder: block-2 seeds 0-1 only)"), fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e_frontier.png"), dpi=150); plt.close(fig)

    # ---------------- integrity
    after = os.path.join(OUT, "hashes_after.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "b3_hashes.py"), after], check=True, capture_output=True)
    hb, ha = json.load(open(os.path.join(OUT, "hashes_before.json"))), json.load(open(after))
    same = {k: hb[k] == ha[k] for k in ("pilot_v1", "pilot_v2", "pilot_v3", "campaign_b1", "campaign_b2", "code", "data", "third_party")}
    b2h = json.load(open(os.path.join(ROOT, "results", "campaign_b2", "hashes_after.json")))
    vs_b2 = {k: all(hb[k].get(f) == h for f, h in b2h[k].items()) for k in ("data", "third_party")}
    ncache = len(os.listdir(os.path.join(OUT, "cache")))
    csize = sum(os.path.getsize(os.path.join(OUT, "cache", f)) for f in os.listdir(os.path.join(OUT, "cache"))) / 2 ** 20

    def md(df, fl=3):
        d = df.copy()
        for c in d.columns:
            if d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{fl}f}")
        return "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n" + \
            "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values)
    L = ["# dpdel campaign block 3 — PrivBayes, mushroom, T6 at converged fits, 10-seed main table, stream, frontier", "",
         f"Command `python experiments/run_campaign_b3.py`, report `python experiments/report_b3.py`. Interpreter {meta['interpreter']} "
         f"(Python {meta['python']}), priority {meta['priority']}, threads 1, no multiprocessing, no GPU, no network. "
         f"Total **{meta['total_min']:.2f} min** (target 75, cap 90). No gates.", "",
         "## Minutes per stage", "", md(pd.DataFrame([dict(stage=k, minutes=v) for k, v in meta["stage_min"].items()]), 2), "",
         "Reductions: " + ("; ".join(meta["reductions"]) if meta["reductions"] else "none"), "",
         "Tests: " + "; ".join(f"{t['checkpoint']}: {t['result'].strip()}" for t in meta["tests"]), "",
         f"Step 0b probe: one RDA-1000 real-MST fit on mushroom = {meta['state'].get('mushroom_fit_probe_sec', float('nan')):.2f} s.", "",
         "## Integrity", "",
         "- byte-identical before/after: " + ", ".join(f"{k} **{v}**" for k, v in same.items()),
         f"- re-verified against the block 2 record before the run: data {vs_b2['data']}, Private-PGM {vs_b2['third_party']}",
         f"- file counts: " + ", ".join(f"{k} {len(hb[k])}" for k in hb), "- full SHA-256 lists in `hashes_before.json` / `hashes_after.json`", "",
         "| file | sha256 (before = after) |", "|---|---|"]
    for grp in ("pilot_v1", "pilot_v2", "pilot_v3", "data"):
        for f, h in hb[grp].items():
            L.append(f"| {f} | {h}{'' if ha[grp].get(f) == h else ' **CHANGED**'} |")
    for grp in ("campaign_b1", "campaign_b2"):
        L.append(f"| results/{grp}/ ({len(hb[grp])} files incl. cache) | all equal: {same[grp]} (see hashes_before.json) |")
    L += ["", "## PrivBayes (dpdel/privbayes.py) and its deviations from the vendored reference", "",
          "- The reference (`third_party/private-pgm/examples/privbayes.py`) takes its network from ektelo's compiled "
          "`privBayesSelect` (not vendored, Laplace, ε/2). The selection is re-implemented from Zhang et al. (TODS 2017):",
          "  - the first attribute is chosen uniformly at random (data-independent);",
          "  - then d−1 exponential-mechanism steps over (unchosen child, parent set);",
          "  - the parent set is every 2-subset of the chosen attributes (all chosen attributes while fewer than 2);",
          "  - score: I(child; parents), natural log, computed exactly on D minus the deleted records via cell lookups in "
          "precomputed 1/2/3-way counts;",
          "  - sensitivity Δ_I = (2/n)·log((n+1)/2) + ((n−1)/n)·log((n+1)/(n−1)) (their non-binary lemma, one tuple replaced);",
          "  - step budget ε_s = √(8·ρ_sel/(d−1)), ρ_sel = 0.3ρ.",
          "- Measurement: Gaussian, replace-one zCDP, ρ_meas = 0.7ρ split equally over the d (attribute ∪ parents) marginals, "
          "σ = √(d/(0.7ρ)). The reference uses Laplace noise.",
          "- Fit (as the reference): negatives clipped at 0, conditional = joint ÷ parent marginal, uniform where the parent "
          "mass is 0. Sampling: i.i.d. ancestral, N = n; log p = Σ log P(x_i | parents). The reference samples per parent "
          "configuration with np.random.",
          f"- λ\\*_PB = **{meta['lambda_star_pb']:.6f}** (numeric root of ρ_del = ρ_rem with every marginal persisting; "
          f"analytic (2 − √3.16)/0.6 = 0.3706). λ\\* for real MST = {meta['lambda_star']:.6f}.",
          "- Accounting: accounting_v3's per-table formula, with selection 0.3ρ fresh in every release and a shared marginal "
          "meaning the same (attribute, parent set).", "",
          "## Other deviations", "",
          "- **Mushroom on real MST.** Mushroom has a constant attribute (one level), so its 1-way table has one cell, and "
          "Private-PGM's RDA Lipschitz step (`eigsh`) fails on a 1×1 operator. The Lipschitz constant is then passed "
          "explicitly, computed in closed form exactly as Private-PGM does for identity measurements (checked equal to "
          "`FactoredInference._lipschitz` on adult: 0.0078984). All other datasets use the unchanged block-2 fit path.",
          "- **Seeding.** Stage 3 reuses block 1 Stage 1's seeding (same base noise, batches and decoys for trials 0–4); "
          "OURS-λ\\* takes the RNG slot of block 1's OURS-0.5. Stages 4 and 6 reuse block 2's seeding schemes exactly.",
          "- Release IDs containing '\\*' are stored as 'star' in cache file names (Windows).",
          f"- cache: {ncache} releases ({csize:.0f} MB). PrivBayes models are pickled whole; MST as in block 1.", "",
          "## B3-1 PrivBayes summary", "", md(PBS, 3), "",
          "## Soundness (PrivBayes and mushroom real MST)", "", md(SN, 3), "",
          "## B3-3 T6 (adult ε=4, RDA-1000) vs block 1 (MD-300)", "", md(T6T, 4), "",
          f"## B3-4 main table at 10 seeds (electricity {int(MT[MT.dataset == 'electricity'].seeds.max())})", "", md(MT, 3), "",
          "## B3-5 stream", "", md(ST, 3), "",
          "## B3-6 frontier" + (" at 4 seeds" if FN is not None else " (Stage 6 dropped by reduction 1: block-2 seeds 0-1 only, re-analysed with the ratio-of-means convention)"), "", md(FR, 3), "",
          "## TOST (all)", "", md(TTd, 4), "",
          "## summary.csv", "", md(SM, 4), ""]
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(L))
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 140)
    print("=== summary.csv ===")
    print(SM.round(4).to_string(index=False))
    print("\n=== main10_table.csv ===")
    print(MT.round(4).to_string(index=False))
    print("\nintegrity", same, "vs block2", vs_b2)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "campaign_b3"))
