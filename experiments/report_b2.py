"""Campaign block 2 report. Usage: python experiments/report_b2.py [OUT]
Raw Stage-2 trial rows (main_table.csv as written by the runner) are preserved as main_trials.csv; main_table.csv
becomes the aggregated B2-2 table."""
import json
import os
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MC = {"REGEN": PAL[0], "SUBTRACT": PAL[1], "OURS-1": PAL[2], "OURS-0.5": PAL[3], "OURS-lam*": PAL[4]}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#666666"})


def sm(df, cond, col):
    d = df
    for k, v in cond.items():
        d = d[d[k] == v]
    return d.groupby("seed")[col].mean()


def ci(x, level=0.90):
    x = np.asarray(x, float)
    k = len(x)
    m = float(np.mean(x)) if k else np.nan
    se = float(np.std(x, ddof=1) / np.sqrt(k)) if k > 1 else np.nan
    tc = stats.t.ppf(0.5 + level / 2, k - 1) if k > 1 else np.nan
    return m, se, m - tc * se, m + tc * se, k


def main(OUT):
    raw = os.path.join(OUT, "main_trials.csv")
    if not os.path.exists(raw):
        shutil.copyfile(os.path.join(OUT, "main_table.csv"), raw)
    M = pd.read_csv(raw)
    C = pd.read_csv(os.path.join(OUT, "convergence.csv"))
    A = pd.read_csv(os.path.join(OUT, "attacks_new.csv"))
    F = pd.read_csv(os.path.join(OUT, "frontier.csv"))
    RT = pd.read_csv(os.path.join(OUT, "real_tstr.csv"))
    SP = pd.read_csv(os.path.join(OUT, "split_check.csv"))
    meta = json.load(open(os.path.join(OUT, "run_meta.json")))
    dec = meta["engine_decision"]
    eng = pd.read_csv(os.path.join(OUT, "engine.csv"))
    IT1 = pd.read_csv(os.path.join(ROOT, "results", "campaign_b1", "iters.csv"))  # read only
    newname = meta["new_dataset"]["name"]
    S = []

    def add(section, metric, mean, se=np.nan, k=np.nan, dataset="", eps=np.nan, method="", note=""):
        S.append(dict(section=section, dataset=dataset, eps=eps, method=method, metric=metric, mean=mean, se=se, k=k,
                      note=note))

    # ---------------- B2-1 convergence
    U = IT1[(IT1.kind == "update") & IT1.seed.isin(C.seed.unique()) & (IT1.trial < C.trial.max() + 1)]
    conv = []
    for e in sorted(C.eps.unique()):
        sets = [(f"MD-{int(it)} (block 1)", U[(U.iters == it) & (U.eps == e)]) for it in sorted(U.iters.unique())]
        sets += [(s, C[(C.setting == s) & (C.eps == e)]) for s in C.setting.unique()]
        for lab, d in sets:
            r = sm(d, dict(method="REGEN"), "churn_multiset")
            o = sm(d, dict(method="OURS-1"), "churn_multiset")
            m, se, lo, hi, k = ci(r / o)
            conv.append(dict(eps=e, setting=lab, regen_churn=r.mean(), ours1_churn=o.mean(), ratio=m, ratio_se=se, seeds=k,
                             tstr_regen=sm(d, dict(method="REGEN"), "tstr_acc").mean(),
                             marg_tv_regen=sm(d, dict(method="REGEN"), "marg_tv").mean(),
                             fit_sec=d[d.method == "REGEN"].fit_sec.median()))
        a = M[(M.dataset == "adult") & (M.eps == e)]
        r, o = sm(a, dict(method="REGEN"), "churn_multiset"), sm(a, dict(method="OURS-1"), "churn_multiset")
        m, se, lo, hi, k = ci(r / o)
        conv.append(dict(eps=e, setting=f"{dec['adopted']}-1000 Stage 2 (other seeds)", regen_churn=r.mean(), ours1_churn=o.mean(),
                         ratio=m, ratio_se=se, seeds=k, tstr_regen=sm(a, dict(method="REGEN"), "tstr_acc").mean(),
                         marg_tv_regen=sm(a, dict(method="REGEN"), "marg_tv").mean(), fit_sec=a[a.method == "REGEN"].fit_sec.median()))
    CV = pd.DataFrame(conv)
    CV.to_csv(os.path.join(OUT, "convergence_summary.csv"), index=False)
    for e in sorted(CV.eps.unique()):
        c = CV[CV.eps == e].set_index("setting")
        r1000 = c.loc[[s for s in c.index if s.startswith("MD-1000")][0], "ratio"]
        r4000 = c.loc["MD-4000", "ratio"]
        add("B2-1 convergence", "ratio % change MD-1000 -> MD-4000 (same seeds/measurements)", 100 * (r4000 - r1000) / r1000,
            dataset="adult", eps=e, note=f"MD-1000 {r1000:.2f} -> MD-4000 {r4000:.2f}")
        for s, r in c.iterrows():
            add("B2-1 convergence", f"ratio [{s}]", r.ratio, r.ratio_se, r.seeds, "adult", e,
                note=f"REGEN {r.regen_churn:.3f}, OURS-1 {r.ours1_churn:.3f}, TSTR {r.tstr_regen:.4f}, mTV {r.marg_tv_regen:.4f}, fit {r.fit_sec:.1f}s")

    # ---------------- B2-2 main table
    rows, tr = [], []
    order = ["adult", "bank-marketing", newname, "census-income"]
    for ds in order:
        rt = RT[RT.dataset == ds].iloc[0]
        for e in (1.0, 4.0):
            d = M[(M.dataset == ds) & (M.eps == e)]
            r, o = sm(d, dict(method="REGEN"), "churn_multiset"), sm(d, dict(method="OURS-1"), "churn_multiset")
            m, se, lo, hi, k = ci(r / o)
            row = dict(dataset=ds, eps=e, n=int(d.n.iloc[0]), d=int(d.d.iloc[0]), seeds=k,
                       trials_per_seed=int(d.groupby("seed").trial.nunique().iloc[0]),
                       regen_churn=r.mean(), regen_churn_se=ci(r)[1], ours1_churn=o.mean(), ours1_churn_se=ci(o)[1],
                       ratio=m, ratio_se=se, regen_churn_aligned=sm(d, dict(method="REGEN"), "churn_aligned").mean(),
                       ours1_churn_aligned=sm(d, dict(method="OURS-1"), "churn_aligned").mean(),
                       tstr_regen=sm(d, dict(method="REGEN"), "tstr_acc").mean(), tstr_ours1=sm(d, dict(method="OURS-1"), "tstr_acc").mean(),
                       marg_tv_regen=sm(d, dict(method="REGEN"), "marg_tv").mean(), marg_tv_ours1=sm(d, dict(method="OURS-1"), "marg_tv").mean(),
                       real_tstr=rt.real_tstr, majority_rate=rt.majority_rate,
                       median_fit_sec=d[d.method == "REGEN"].fit_sec.median(),
                       median_couple_sec_ours1=d[d.method == "OURS-1"].couple_sec.median(),
                       median_sample_sec_regen=d[d.method == "REGEN"].couple_sec.median(),
                       frac_edges_shared=d[d.method == "REGEN"].frac_edges_shared.mean())
            for met, mar in (("tstr_acc", 0.01), ("marg_tv", 0.005)):
                dd = (sm(d, dict(method="OURS-1"), met) - sm(d, dict(method="REGEN"), met)).dropna()
                mm, s_, l_, h_, kk = ci(dd)
                eq = bool(l_ > -mar and h_ < mar)
                tr.append(dict(dataset=ds, eps=e, comparison="OURS-1 - REGEN", metric=met, margin=mar, mean_diff=mm, se=s_,
                               ci90_lo=l_, ci90_hi=h_, df=kk - 1, equivalent=eq))
                row[f"tost_{met}"] = "equivalent" if eq else "not shown"
            rows.append(row)
            add("B2-2 main", "ratio REGEN/OURS-1", m, se, k, ds, e,
                note=f"REGEN {row['regen_churn']:.3f}, OURS-1 {row['ours1_churn']:.3f}; TOST tstr {row['tost_tstr_acc']}, "
                     f"mTV {row['tost_marg_tv']}; real TSTR {rt.real_tstr:.4f}, majority {rt.majority_rate:.4f}, "
                     f"synthetic TSTR {row['tstr_regen']:.4f}")
    MT = pd.DataFrame(rows)
    MT.to_csv(os.path.join(OUT, "main_table.csv"), index=False)
    TT = pd.DataFrame(tr)
    TT.to_csv(os.path.join(OUT, "tost.csv"), index=False)
    add("B2-2 main", "TOST equivalent (OURS-1 vs REGEN)", int(TT.equivalent.sum()), k=len(TT))

    # ---------------- B2-3 attacks on the new dataset
    meths = ["REGEN", "SUBTRACT", "OURS-1", "OURS-0.5", "OURS-lam*"]
    snd = []
    for e in (1.0, 4.0):
        for mth in meths:
            for att, cr, cg in (("pick_marg_w", "ceil_marg_w_rig", "ceil_marg_w_gauss"), ("pick_rem1", "ceil_rem1_rig", "ceil_rem1_gauss"),
                                ("pick_rem2", "ceil_rem2_rig", "ceil_rem2_gauss")):
                m, se, lo, hi, k = ci(sm(A, dict(eps=e, method=mth), att))
                q = A[(A.eps == e) & (A.method == mth)]
                snd.append(dict(eps=e, method=mth, attack=att, pick=m, se=se, ceil_rigorous=q[cr].mean(),
                                ceil_gauss=q[cg].mean(), sound=bool(m <= q[cr].mean() + 2 * se), above_gauss=bool(m > q[cg].mean()),
                                frac_edges_shared=q.frac_edges_shared.mean(), rho_del_u=q.rho_del_u.mean(),
                                rho_rem_u=q.rho_rem_u.mean(), rho_del_worst_u=q.rho_del_worst_u.mean(),
                                rho_rem_worst_u=q.rho_rem_worst_u.mean()))
    SN = pd.DataFrame(snd)
    SN.to_csv(os.path.join(OUT, "attacks_new_summary.csv"), index=False)
    add("B2-3 attacks", "cases sound (pick <= rigorous + 2SE)", int(SN.sound.sum()), k=len(SN), dataset=newname)
    add("B2-3 attacks", "cases pick > Gaussian reference", int(SN.above_gauss.sum()), k=len(SN), dataset=newname,
        note="; ".join(f"{r.method} e{r.eps:g} {r.attack} {r.pick:.3f}>{r.ceil_gauss:.3f}" for _, r in SN[SN.above_gauss].iterrows()))
    for e in (1.0, 4.0):
        s = SN[(SN.eps == e) & (SN.method == "SUBTRACT") & (SN.attack == "pick_marg_w")].iloc[0]
        add("B2-3 attacks", "SUBTRACT A-MARG-W (pitfall)", s.pick, s.se, 10, newname, e)
    A["gain"] = A.pick_rem2 - A.pick_rem1
    g_reg = sm(A, dict(eps=4.0, method="REGEN"), "gain")
    m, se, lo, hi, k = ci(g_reg)
    add("B2-3 attacks", "REGEN A-REM gain (two - one release), eps=4", m, se, k, newname, 4.0, "REGEN", f"90%CI [{lo:+.4f},{hi:+.4f}]")
    for mth in ("OURS-0.5", "OURS-lam*", "OURS-1"):
        g = sm(A, dict(eps=4.0, method=mth), "gain")
        m, se, lo, hi, k = ci(g)
        add("B2-3 attacks", "A-REM gain, eps=4", m, se, k, newname, 4.0, mth, f"90%CI [{lo:+.4f},{hi:+.4f}]")
        m, se, lo, hi, k = ci(g_reg - g)
        add("B2-3 attacks", "reduction of REGEN's A-REM gain (REGEN gain - method gain), eps=4", m, se, k, newname, 4.0, mth,
            f"90%CI [{lo:+.4f},{hi:+.4f}]")
    for _, r in SN.iterrows():
        add("B2-3 picks", r.attack, r.pick, r.se, 10, newname, r.eps, r.method,
            f"ceil rig {r.ceil_rigorous:.3f} gauss {r.ceil_gauss:.3f}; edges shared {r.frac_edges_shared:.3f}; "
            f"rho_del/rho {r.rho_del_u:.3f} (worst {r.rho_del_worst_u:.3f}), rho_rem/rho {r.rho_rem_u:.3f} (worst {r.rho_rem_worst_u:.3f})")

    # ---------------- B2-4 frontier
    F["worst_real_u"] = np.maximum(F.rho_del_u, F.rho_rem_u)
    F["worst_guar_u"] = np.maximum(F.rho_del_worst_u, F.rho_rem_worst_u)
    fr = []
    for e in sorted(F.eps.unique()):
        for lab in F.method.unique():
            q = F[(F.eps == e) & (F.method == lab)]
            m, se, _, _, k = ci(sm(q, {}, "churn_multiset"))
            fr.append(dict(eps=e, method=lab, lam=q.lam.iloc[0], churn=m, churn_se=se, seeds=k,
                           frac_edges_shared=q.frac_edges_shared.mean(), rho_del_u=q.rho_del_u.mean(),
                           rho_del_u_max=q.rho_del_u.max(), rho_rem_u=q.rho_rem_u.mean(), rho_rem_u_max=q.rho_rem_u.max(),
                           rho_del_worst_u=q.rho_del_worst_u.mean(), rho_rem_worst_u=q.rho_rem_worst_u.mean(),
                           worst_person_real_u=q.worst_real_u.mean(), worst_person_real_u_max=q.worst_real_u.max(),
                           worst_person_guar_u=q.worst_guar_u.mean(), eps_worst_real=q[["eps_del", "eps_rem"]].max(axis=1).mean(),
                           eps_worst_guar=q[["eps_del_worst", "eps_rem_worst"]].max(axis=1).mean()))
    FR = pd.DataFrame(fr)
    FR.to_csv(os.path.join(OUT, "frontier_summary.csv"), index=False)
    for e in sorted(FR.eps.unique()):
        q = FR[(FR.eps == e) & (FR.method != "REGEN")]
        for col, nm in (("churn", "churn"), ("worst_person_real_u", "realised worst-person rho"),
                        ("worst_person_guar_u", "guaranteed worst-person rho")):
            b = q.loc[q[col].idxmin()]
            add("B2-4 frontier", f"lambda minimising {nm} (grid)", b.lam, dataset="adult", eps=e,
                note=f"value {b[col]:.4f}; grid " + ", ".join(f"{r.lam:.3g}:{r[col]:.3f}" for _, r in q.iterrows()))
        add("B2-4 frontier", "continuous minimax lambda: persist (3-sqrt7) / guaranteed ((4-sqrt10)/3)", meta["lambda_star"],
            dataset="adult", eps=e, note=f"guaranteed {(4 - np.sqrt(10)) / 3:.4f}")
    SM = pd.DataFrame(S)
    SM.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    # ---------------- figures
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, e in zip(axs, (1.0, 4.0)):
        c = CV[(CV.eps == e) & ~CV.setting.str.contains("Stage 2")]
        xs = {"MD-300": 300, "MD-1000": 1000, "MD-4000": 4000}
        md = c[c.setting.str.startswith("MD")]
        xv = [xs[s.split(" ")[0]] for s in md.setting]
        ax.errorbar(xv, md.ratio, yerr=2 * md.ratio_se, fmt="o-", color=PAL[0], lw=2, capsize=3, label="MD (same seeds)")
        rd = c[~c.setting.str.startswith("MD")]
        ax.errorbar([1000] * len(rd), rd.ratio, yerr=2 * rd.ratio_se, fmt="D", color=PAL[1], ms=7, capsize=3,
                    label=f"{dec['adopted']}-1000 (same seeds)")
        s2 = CV[(CV.eps == e) & CV.setting.str.contains("Stage 2")]
        ax.errorbar([1150], s2.ratio, yerr=2 * s2.ratio_se, fmt="s", color=PAL[2], ms=7, capsize=3,
                    label=f"{dec['adopted']}-1000 main table (5 seeds)")
        ax.set_xscale("log"); ax.set_xticks([300, 1000, 4000]); ax.set_xticklabels(["300", "1000", "4000"])
        ax.set_title(f"adult, eps={e:g}"); ax.set_xlabel("estimation iterations")
    axs[0].set_ylabel("churn ratio REGEN / OURS-1 (+-2 SE)"); axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle("(a) Churn ratio vs fit convergence", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_a_ratio_vs_iters.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (_, r) in enumerate(MT.iterrows()):
        ax.bar(i - 0.2, r.regen_churn, 0.38, yerr=2 * r.regen_churn_se, color=PAL[0], label="REGEN" if i == 0 else None)
        ax.bar(i + 0.2, r.ours1_churn, 0.38, yerr=2 * r.ours1_churn_se, color=PAL[2], label="OURS-1" if i == 0 else None)
        ax.text(i, max(r.regen_churn, r.ours1_churn) + 0.03, f"x{r.ratio:.1f}", ha="center", fontsize=8, color="#191919")
    ax.set_xticks(range(len(MT))); ax.set_xticklabels([f"{r.dataset[:11]}\neps={r.eps:g}" for _, r in MT.iterrows()], fontsize=8)
    ax.set_ylabel("churn (multiset)"); ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"(b) Main table: single-deletion churn on real MST ({dec['adopted']}-1000), 5 seeds")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_b_main_churn.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, att in zip(axs, ("pick_marg_w", "pick_rem1", "pick_rem2")):
        q = SN[SN.attack == att]
        for mth in meths:
            z = q[q.method == mth]
            ax.errorbar(z.ceil_gauss, z.pick, yerr=2 * z.se, fmt="o", color=MC[mth], ms=5, capsize=2, label=mth)
            ax.scatter(z.ceil_rigorous, z.pick, marker="|", s=90, color=MC[mth])
        ax.plot([0.5, 1], [0.5, 1], ls="--", color="#666666", lw=1); ax.set_xlim(0.5, 1.02); ax.set_ylim(0.45, 1.02)
        ax.set_title({"pick_marg_w": "A-MARG-W (deleted)", "pick_rem1": "A-REM one release", "pick_rem2": "A-REM two releases"}[att])
        ax.set_xlabel("ceiling (dot Gaussian, tick rigorous)")
    axs[0].set_ylabel("pick +- 2 SE"); axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"(c) {newname}: table-attack picks against both ceilings (10 seeds x 100 trials, 20 exchangeable decoys)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_c_new_attacks.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, len(FR.eps.unique()), figsize=(6 * len(FR.eps.unique()), 4), squeeze=False)
    for ax, e in zip(axs[0], sorted(FR.eps.unique())):
        q = FR[(FR.eps == e) & (FR.method != "REGEN")].sort_values("lam")
        ax.plot(q.worst_person_real_u, q.churn, "o-", color=PAL[2], lw=2, label="realised")
        ax.plot(q.worst_person_guar_u, q.churn, "s--", color=PAL[3], lw=2, label="guaranteed")
        for _, r in q.iterrows():
            ax.annotate(f"lam={r.lam:.3g}", (r.worst_person_guar_u, r.churn), textcoords="offset points", xytext=(5, 3), fontsize=7)
        rg = FR[(FR.eps == e) & (FR.method == "REGEN")].iloc[0]
        ax.plot(rg.worst_person_real_u, rg.churn, "D", color=PAL[0], ms=8, label="REGEN")
        ax.set_xlabel("worst-person rho / rho (max of deleted, remaining)"); ax.set_ylabel("churn (multiset)")
        ax.set_title(f"adult, eps={e:g}")
    axs[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("(d) lambda frontier: churn vs worst-person privacy loss", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_d_frontier.png"), dpi=150); plt.close(fig)

    # ---------------- integrity
    after = os.path.join(OUT, "hashes_after.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "b2_hashes.py"), after], check=True, capture_output=True)
    hb, ha = json.load(open(os.path.join(OUT, "hashes_before.json"))), json.load(open(after))
    same = {k: hb[k] == ha[k] for k in ("pilot_v1", "pilot_v2", "pilot_v3", "campaign_b1", "code", "third_party")}
    same["data_existing_files"] = all(ha["data"].get(f) == h for f, h in hb["data"].items())
    b1h = json.load(open(os.path.join(ROOT, "results", "campaign_b1", "hashes_after.json")))
    vs_b1 = {k: all(hb[k].get(f) == h for f, h in b1h[k].items()) for k in ("data", "third_party")}
    ncache = len(os.listdir(os.path.join(OUT, "cache")))
    csize = sum(os.path.getsize(os.path.join(OUT, "cache", f)) for f in os.listdir(os.path.join(OUT, "cache"))) / 2 ** 20
    nm = meta["new_dataset"]["meta"]

    def md(df, fl=3):
        d = df.copy()
        for c in d.columns:
            if d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{fl}f}")
        return "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n" + \
            "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values)
    egs = eng[eng.iters == 1000].groupby("engine").agg(sec=("sec", "mean"), max_clique_tv=("max_clique_tv_vs_md4000", "mean")).reset_index()
    sp = SP.copy(); sp["attribute"] = [meta["new_dataset"]["cols"][i] for i in sp.attribute]
    L = ["# dpdel campaign block 2 — converged headline numbers", "",
         f"Command `python experiments/run_campaign_b2.py` (after `experiments/b2_engine.py` and `experiments/download_b2.py`); "
         f"report `python experiments/report_b2.py`. Interpreter {meta['interpreter']} (Python {meta['python']}), priority "
         f"{meta['priority']}, threads 1, no multiprocessing, no GPU. Main run **{meta['total_min']:.2f} min**, plus the engine "
         f"check {dec['minutes']:.2f} min = **{meta['total_min'] + dec['minutes']:.2f} min** (target 75, cap 90). No gates.", "",
         "## Minutes per stage", "", md(pd.DataFrame([dict(stage=k, minutes=v) for k, v in meta["stage_min"].items()]
                                                   + [dict(stage="engine check (Step 0a)", minutes=dec["minutes"])]), 2), "",
         "Reductions: " + ("; ".join(meta["reductions"]) if meta["reductions"] else "none"), "",
         "Tests: " + "; ".join(f"{t['checkpoint']}: {t['result'].strip()}" for t in meta["tests"]), "",
         "## Integrity", "",
         f"- byte-identical before/after: pilot_v1 **{same['pilot_v1']}**, pilot_v2 **{same['pilot_v2']}**, pilot_v3 "
         f"**{same['pilot_v3']}**, campaign_b1 incl. cache **{same['campaign_b1']}** ({len(hb['campaign_b1'])} files)",
         f"- earlier code ({len(hb['code'])} files) unchanged **{same['code']}**; existing data files unchanged "
         f"**{same['data_existing_files']}**; Private-PGM unchanged **{same['third_party']}**",
         f"- re-verified against the block-1 record before the run: data {vs_b1['data']}, Private-PGM {vs_b1['third_party']}",
         "- full SHA-256 lists in `hashes_before.json` / `hashes_after.json`", "", "| file | sha256 (before = after) |", "|---|---|"]
    for grp in ("pilot_v1", "pilot_v2", "pilot_v3", "data"):
        for f, h in hb[grp].items():
            L.append(f"| {f} | {h}{'' if ha[grp].get(f) == h else ' **CHANGED**'} |")
    L.append(f"| results/campaign_b1/ ({len(hb['campaign_b1'])} files incl. cache) | see hashes_before.json; all equal: {same['campaign_b1']} |")
    L += ["", "## Engine decision (Step 0a)", "",
          "Three adult measurement sets (eps 1, 4, 1). Reference: MD 4000 iterations of the same measurements.", "", md(egs, 4), "",
          f"IG: TV ≤ MD-1000 on all sets {dec['IG']['tv_ok_all_sets']}, speed-up {dec['IG']['speedup']:.2f}x; RDA: "
          f"{dec['RDA']['tv_ok_all_sets']}, {dec['RDA']['speedup']:.2f}x. Both qualify; **adopted {dec['adopted']}-1000** (the faster). "
          f"All Stage 2–4 fits use {dec['adopted']} with exactly 1000 iterations, cold start, zero init. Stage 1 uses MD-4000 as "
          f"specified, plus (extra) {dec['adopted']}-1000 on the same measurements. The full table is in `engine.csv`.", "",
          "## Fourth dataset", "",
          f"- `default-of-credit-card-clients` was requested by name and OpenML returned HTTP 404 (no active dataset by that "
          f"name). Per the brief, the fallback was used: **{nm['openml_name']}**, OpenML id {nm['data_id']} version {nm['version']}, "
          f"{nm['url']}, shape {nm['shape']}, md5 {nm['md5_checksum']}, csv sha256 {nm['sha256']}, target `{nm['default_target']}`. "
          "This was the only network use.",
          f"- Preprocessing: `dpdel.data.encode`, exactly as adult. That means numeric columns go into **8 equal-width bins** "
          f"(adult's actual rule; the brief says 'quantile', but adult has always used equal-width, so 'exactly as adult' was "
          f"followed). Categorical columns with > 16 levels → 15 + OTHER. No id-like column (max distinct 5,266 of 45,312; "
          f"`date` is a time index, kept). Split 80/20, stratified, random_state 0 → train {meta['new_dataset']['n']}, d "
          f"{meta['new_dataset']['d']}, all attributes ≤ 8 levels.",
          f"- Split check (chi-square per attribute; reported, not a stop): one attribute below 0.001 — "
          + ", ".join(f"{r.attribute} p={r.chi2_p:.1e}" for _, r in sp[sp.chi2_p < 0.001].iterrows())
          + " (the time index: a stratified random split leaves a mild date imbalance). Others: "
          + ", ".join(f"{r.attribute} {r.chi2_p:.3f}" for _, r in sp[sp.chi2_p >= 0.001].iterrows()) + ".", "",
          "## Deviations", "",
          f"- Engine {dec['adopted']} instead of MD for Stages 2–4 (Step 0a rule). Stage 1 is MD-4000 as specified. Block 1's "
          "300- and 1000-iteration numbers are MD.",
          "- Stage 1 uses block 1 Stage 3's exact seeding (`[30, seed, eps]`). Its measurements are identical to block 1's "
          "300/1000-iteration runs on seeds 0–1, trials 0–1, so the iteration count is the only difference.",
          "- fourth dataset = electricity (fallback); equal-width bins as adult (see above).",
          "- pytest at the start and end of the run.",
          f"- cache: {ncache} releases ({csize:.0f} MB), as in block 1 (rows not stored; `b1.Cache.regenerate`).", "",
          "## B2-1 convergence (adult; ratios per seed)", "", md(CV, 3), "",
          "## B2-2 main table", "", md(MT[["dataset", "eps", "n", "d", "seeds", "trials_per_seed", "regen_churn", "ours1_churn", "ratio",
                                           "ratio_se", "tost_tstr_acc", "tost_marg_tv", "tstr_regen", "real_tstr", "majority_rate",
                                           "marg_tv_regen", "median_fit_sec", "median_couple_sec_ours1", "frac_edges_shared"]], 3), "",
          "### TOST (OURS-1 − REGEN; df = seeds − 1)", "", md(TT, 4), "",
          f"## B2-3 attacks on {newname}", "", md(SN, 3), "",
          "## B2-4 λ frontier (adult)", "", md(FR, 3), "",
          "## summary.csv (non-pick rows)", "", md(SM[SM.section != "B2-3 picks"], 4), ""]
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(L))

    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 150)
    print("=== summary.csv ===")
    print(SM.round(4).to_string(index=False))
    print("\n=== main_table.csv ===")
    print(MT.round(4).to_string(index=False))
    print("\nintegrity", same, "vs block1", vs_b1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "campaign_b2"))
