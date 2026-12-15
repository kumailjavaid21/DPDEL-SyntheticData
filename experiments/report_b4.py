"""Campaign block 4 report. Usage: python experiments/report_b4.py [OUT]"""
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
sys.path.insert(0, ROOT)
from dpdel import b3  # noqa: E402

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#666666"})
sm, ci_t = b3.seed_means, b3.ci_t


def ci2(x):
    m, se, lo, hi, k = ci_t(x)
    return m, se, k


def main(OUT):
    meta = json.load(open(os.path.join(OUT, "run_meta.json")))
    A = pd.read_csv(os.path.join(OUT, "arem_census_targets.csv"))
    S, AS = [], []

    def add(section, metric, value, lo=np.nan, hi=np.nan, k=np.nan, dataset="", eps=np.nan, method="", note=""):
        S.append(dict(section=section, dataset=dataset, eps=eps, method=method, metric=metric, value=value, ci90_lo=lo,
                      ci90_hi=hi, k=k, note=note))

    # ---------------- B4-1 census PrivBayes A-REM
    readings = {}
    for e in sorted(A.eps.unique()):
        q = A[A.eps == e]
        res = {}
        for stat, ceil_r, ceil_g in (("pick_rem1", "ceil_rem1_rig", "ceil_rem1_gauss"),
                                     ("pick_rem2_regen", "ceil_rem2_regen_rig", "ceil_rem2_regen_gauss"),
                                     ("pick_rem2_ours", "ceil_rem2_ours_rig", "ceil_rem2_ours_gauss")):
            m, se, k = ci2(sm(q, {}, stat))
            cr, cg = q[ceil_r].mean(), q[ceil_g].mean()
            tstat = (m - cr) / se
            p = float(1 - stats.t.cdf(tstat, k - 1))
            sound = bool(m <= cr + 2 * se)
            res[stat] = sound
            AS.append(dict(eps=e, statistic=stat, mean=m, se=se, k=k, n_targets=len(q), ceil_rigorous=cr, ceil_gauss=cg,
                           sound=sound, t_vs_ceiling=tstat, p_one_sided=p, above_gauss=bool(m > cg)))
        m, se, k = ci2(sm(q, {}, "pick_null"))
        ok = bool(abs(m - 0.5) <= 2 * se)
        AS.append(dict(eps=e, statistic="pick_null", mean=m, se=se, k=k, n_targets=len(q), ceil_rigorous=0.5, ceil_gauss=0.5,
                       sound=np.nan, t_vs_ceiling=(m - 0.5) / se, p_one_sided=np.nan, above_gauss=np.nan, decoys_ok=ok))
        j0 = q[q.target_j == 0]
        m0, se0, k0 = ci2(sm(j0, {}, "pick_rem1"))
        j05 = j0[j0.seed < 5]
        AS.append(dict(eps=e, statistic="pick_rem1 first target only (block 3 design)", mean=m0, se=se0, k=k0, n_targets=len(j0),
                       ceil_rigorous=q.ceil_rem1_rig.mean(), ceil_gauss=q.ceil_rem1_gauss.mean(),
                       note=f"seeds 0-4 only (exactly block 3's 15 trials): {j05.pick_rem1.mean():.3f}"))
        allsound = all(res.values())
        readings[e] = "(c) decoys not OK" if not ok else ("(a) sound and decoys OK" if allsound else "(b) NOT sound, decoys OK")
    ASd = pd.DataFrame(AS)
    ASd.to_csv(os.path.join(OUT, "arem_census_summary.csv"), index=False)
    for _, r in ASd.iterrows():
        add("B4-1 census PB A-REM", r.statistic, r["mean"], r["mean"] - 2 * r.se, r["mean"] + 2 * r.se, r.k, "census-income", r.eps,
            note=(f"rigorous {r.ceil_rigorous:.3f}, gauss {r.ceil_gauss:.3f}; sound={r.sound}; one-sided t {r.t_vs_ceiling:+.2f}, "
                  f"p={r.p_one_sided:.3f}" if r.statistic.startswith("pick_rem") and "first" not in r.statistic else
                  (f"decoys OK={r.get('decoys_ok')}" if r.statistic == "pick_null" else str(r.get("note", "")))) + " (CI = mean +- 2SE)")
    for e, rd in readings.items():
        add("B4-1 census PB A-REM", "READING", np.nan, eps=e, dataset="census-income", note=rd)

    # ---------------- B4-2 frontier at 6 seeds
    F0 = pd.read_csv(os.path.join(ROOT, "results", "campaign_b3", "frontier4.csv"))  # block 2 seeds 0-1, read only
    FN = pd.read_csv(os.path.join(OUT, "frontier_new.csv"))
    F6 = pd.concat([F0, FN], ignore_index=True)
    F6.to_csv(os.path.join(OUT, "frontier6.csv"), index=False)
    F6["worst_real_u"] = np.maximum(F6.rho_del_u, F6.rho_rem_u)
    F6["worst_guar_u"] = np.maximum(F6.rho_del_worst_u, F6.rho_rem_worst_u)
    fr = []
    for e in sorted(F6.eps.unique()):
        q = F6[F6.eps == e]
        o1 = sm(q, dict(method="OURS-1"), "churn_multiset")
        for lab in q.method.unique():
            z = sm(q, dict(method=lab), "churn_multiset")
            r, lo, hi, k = b3.ratio_boot(z.values, o1.loc[z.index].values)
            label = "lower" if hi < 1 else ("higher" if lo > 1 else "inconclusive")
            if lab == "OURS-1":
                label = "(reference)"
            w = q[q.method == lab]
            fr.append(dict(eps=e, method=lab, lam=w.lam.iloc[0], seeds=k, churn=z.mean(), churn_vs_ours1=r, ci90_lo=lo, ci90_hi=hi,
                           label=label, worst_real_mean=w.worst_real_u.mean(), worst_real_min=w.worst_real_u.min(),
                           worst_real_max=w.worst_real_u.max(), worst_guar=w.worst_guar_u.mean(), frac_edges_shared=w.frac_edges_shared.mean()))
            add("B4-2 frontier (6 seeds)", f"{lab}: churn / OURS-1", r, lo, hi, k, "adult", e, lab,
                f"{label}; churn {z.mean():.3f}; worst-person rho realised {w.worst_real_u.mean():.3f} "
                f"[{w.worst_real_u.min():.3f},{w.worst_real_u.max():.3f}], guaranteed {w.worst_guar_u.mean():.3f}")
    FR = pd.DataFrame(fr)
    FR.to_csv(os.path.join(OUT, "frontier6_summary.csv"), index=False)

    # ---------------- B4-3 streams at 6 seeds
    keep_s = ["(ii) 3x10 lam=1", "(iii) 1x30 lam=1", "(v) 3x10 lam*"]
    S0 = pd.read_csv(os.path.join(ROOT, "results", "campaign_b3", "stream.csv"))
    S0 = S0[S0.strategy.isin(keep_s)].assign(seed=0, source="block3", regen_mean_batch_churn=np.nan)
    U0 = pd.read_csv(os.path.join(ROOT, "results", "campaign_b3", "stream_updates.csv"))
    U0 = U0[U0.strategy.isin(keep_s)].assign(seed=0, regen_update_churn=np.nan, regen_cum_churn=np.nan)
    SN = pd.read_csv(os.path.join(OUT, "stream_new.csv"))
    UN = pd.read_csv(os.path.join(OUT, "stream_new_updates.csv"))
    ST6 = pd.concat([S0, SN], ignore_index=True)
    ST6.to_csv(os.path.join(OUT, "stream6.csv"), index=False)
    U6 = pd.concat([U0, UN], ignore_index=True)
    U6.to_csv(os.path.join(OUT, "stream6_updates.csv"), index=False)
    ss = []
    for e in sorted(ST6.eps.unique()):
        for sname in keep_s:
            q = ST6[(ST6.eps == e) & (ST6.strategy == sname)]
            mc, sec_, k = ci2(q.cum_churn.values)
            mu, seu, _ = ci2(q.mean_update_churn.values)
            rg = q.regen_mean_batch_churn.dropna()
            mr_, ser, kr = ci2(rg.values) if len(rg) > 1 else (np.nan, np.nan, 0)
            ss.append(dict(eps=e, strategy=sname, seeds=k, cum_churn=mc, cum_churn_se=sec_, update_churn=mu, update_churn_se=seu,
                           regen_batch_churn=mr_, regen_batch_churn_se=ser, regen_seeds=kr,
                           eps_rem_mean=q.eps_rem.mean(), eps_rem_min=q.eps_rem.min(), eps_rem_max=q.eps_rem.max(),
                           eps_rem_guar=q.eps_rem_worst.mean(), eps_del_mean=q.eps_del_max.mean(), eps_del_min=q.eps_del_max.min(),
                           eps_del_max=q.eps_del_max.max(), eps_del_guar=q.eps_del_worst.mean()))
            add("B4-3 streams (6 seeds)", f"{sname}: cumulative churn", mc, mc - 2 * sec_, mc + 2 * sec_, k, "adult", e,
                note=f"per-update {mu:.3f}+-{seu:.3f}; REGEN per-batch {mr_:.3f} (seeds 1-5); eps rem {q.eps_rem.mean():.2f} "
                     f"[{q.eps_rem.min():.2f},{q.eps_rem.max():.2f}] guar {q.eps_rem_worst.mean():.2f}; eps del {q.eps_del_max.mean():.2f} "
                     f"[{q.eps_del_max.min():.2f},{q.eps_del_max.max():.2f}] guar {q.eps_del_worst.mean():.2f}")
        a = ST6[(ST6.eps == e) & (ST6.strategy == "(v) 3x10 lam*")].set_index("seed").cum_churn
        b_ = ST6[(ST6.eps == e) & (ST6.strategy == "(ii) 3x10 lam=1")].set_index("seed").cum_churn
        d = (a - b_).dropna()
        m, se, lo, hi, k = ci_t(d.values)
        lab = "lam* lower" if hi < 0 else ("lam* higher" if lo > 0 else "inconclusive")
        ss.append(dict(eps=e, strategy="(v) - (ii) paired cumulative churn", seeds=k, cum_churn=m, cum_churn_se=se,
                       note=f"90%CI [{lo:+.3f},{hi:+.3f}] {lab}"))
        add("B4-3 streams (6 seeds)", "(v) - (ii) cumulative churn (paired)", m, lo, hi, k, "adult", e, note=lab)
    SS = pd.DataFrame(ss)
    SS.to_csv(os.path.join(OUT, "stream6_summary.csv"), index=False)

    # ---------------- B4-4 PrivBayes A-REM gains at eps = 4
    pp = os.path.join(OUT, "pb_arem_targets.csv")
    P4 = pd.read_csv(pp) if os.path.exists(pp) else pd.DataFrame()
    P4 = pd.concat([P4, A[A.eps == 4.0]], ignore_index=True)
    P4.to_csv(os.path.join(OUT, "pb_arem_targets_all.csv"), index=False)
    P4["gain_regen"] = P4.pick_rem2_regen - P4.pick_rem1
    P4["gain_ours"] = P4.pick_rem2_ours - P4.pick_rem1
    pg = []
    for ds in ["adult", "bank-marketing", "electricity", "mushroom", "census-income"]:
        q = P4[P4.dataset == ds]
        if q.empty:
            continue
        gr, go = sm(q, {}, "gain_regen"), sm(q, {}, "gain_ours")
        m1, se1, lo1, hi1, k = ci_t(gr.values)
        m2, se2, lo2, hi2, _ = ci_t(go.values)
        m3, se3, lo3, hi3, _ = ci_t((gr - go).values)
        lab = "reduced" if lo3 > 0 else ("increased" if hi3 < 0 else "inconclusive")
        pg.append(dict(dataset=ds, eps=4.0, seeds=k, targets=len(q), regen_gain=m1, regen_lo=lo1, regen_hi=hi1, ours_gain=m2, ours_lo=lo2,
                       ours_hi=hi2, reduction=m3, red_lo=lo3, red_hi=hi3, label=lab,
                       pick_rem1=q.pick_rem1.mean(), pick_rem2_regen=q.pick_rem2_regen.mean(), pick_rem2_ours=q.pick_rem2_ours.mean()))
        add("B4-4 PB A-REM gains (eps=4)", "REGEN gain (rem2 - rem1)", m1, lo1, hi1, k, ds, 4.0, "REGEN")
        add("B4-4 PB A-REM gains (eps=4)", "OURS-lam*PB gain", m2, lo2, hi2, k, ds, 4.0, "OURS-lam*PB")
        add("B4-4 PB A-REM gains (eps=4)", "reduction (REGEN gain - OURS gain)", m3, lo3, hi3, k, ds, 4.0, note=lab)
    PG = pd.DataFrame(pg)
    PG.to_csv(os.path.join(OUT, "pb_arem_summary.csv"), index=False)
    SM = pd.DataFrame(S)
    SM.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    # ---------------- figures
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, e in zip(axs, sorted(A.eps.unique())):
        q = A[A.eps == e]
        cols = [("pick_rem1", "one release (REGEN)", PAL[0]), ("pick_rem2_regen", "two releases REGEN", PAL[1]),
                ("pick_rem2_ours", "two releases OURS-lam*PB", PAL[3]), ("pick_null", "null control", "#9c9c9c")]
        for i, (c, lab, col) in enumerate(cols):
            v = sm(q, {}, c)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v.values, color=col, s=18, label=lab)
            m, se, _ = ci2(v.values)
            ax.errorbar(i + 0.3, m, yerr=2 * se, fmt="D", color=col, ms=6, capsize=3)
        ax.axhline(0.5, color="#666666", lw=0.8)
        ax.hlines(q.ceil_rem1_rig.mean(), -0.4, 0.6, color=PAL[0], ls="--", lw=1)
        ax.hlines(q.ceil_rem2_regen_rig.mean(), 0.6, 1.6, color=PAL[1], ls="--", lw=1)
        ax.hlines(q.ceil_rem2_ours_rig.mean(), 1.6, 2.6, color=PAL[3], ls="--", lw=1)
        ax.set_xticks(range(4)); ax.set_xticklabels(["rem1", "rem2 REGEN", "rem2 OURS", "null"])
        ax.set_title(f"eps={e:g}: per-seed means; dashed = rigorous ceiling")
    axs[0].set_ylabel("pick rate"); axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle("(a) Census PrivBayes A-REM, 10 seeds x 30 targets: re-check of block 3's 0.687", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_a_census_arem.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for ax, e in zip(axs, sorted(FR.eps.unique())):
        q = FR[(FR.eps == e) & (FR.method != "REGEN")].sort_values("lam")
        ax.errorbar(q.worst_real_mean, q.churn, xerr=[np.clip(q.worst_real_mean - q.worst_real_min, 0, None), np.clip(q.worst_real_max - q.worst_real_mean, 0, None)],
                    fmt="o-", color=PAL[2], lw=2, capsize=2, label="realised (range over trials)")
        ax.plot(q.worst_guar, q.churn, "s--", color=PAL[3], lw=2, label="guaranteed")
        for _, r in q.iterrows():
            ax.annotate(f"lam={r.lam:.3g}", (r.worst_guar, r.churn), textcoords="offset points", xytext=(5, 3), fontsize=7)
        g = FR[(FR.eps == e) & (FR.method == "REGEN")].iloc[0]
        ax.plot(g.worst_real_mean, g.churn, "D", color=PAL[0], ms=8, label="REGEN")
        ax.set_xlabel("worst-person rho / rho"); ax.set_ylabel("churn"); ax.set_title(f"adult, eps={e:g} ({int(q.seeds.max())} seeds)")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("(b) lambda frontier at 6 seeds", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_b_frontier6.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    for j, e in enumerate(sorted(ST6.eps.unique())):
        ax = axs[0, j]
        for i, sname in enumerate(keep_s):
            q = U6[(U6.eps == e) & (U6.strategy == sname)]
            g = q.groupby("requests_done").cum_churn
            m, lo, hi = g.mean(), g.min(), g.max()
            ax.plot(m.index, m.values, "o-", color=PAL[i], lw=2, label=sname)
            ax.fill_between(m.index, lo.values, hi.values, color=PAL[i], alpha=0.18, lw=0)
        q = U6[(U6.eps == e) & U6.regen_cum_churn.notna()].groupby("requests_done").regen_cum_churn.mean()
        ax.plot(q.index, q.values, "x--", color="#666666", label="REGEN rows at (ii)'s batches")
        ax.set_ylim(0, 1); ax.set_title(f"cumulative churn, eps={e:g} (band = seed range)"); ax.set_xlabel("requests served")
        ax = axs[1, j]
        q = SS[(SS.eps == e) & SS.strategy.isin(keep_s)].set_index("strategy").loc[keep_s]
        xx = np.arange(len(keep_s))
        ax.bar(xx - 0.3, q.eps_rem_mean, 0.19, color=PAL[0], yerr=[np.clip(q.eps_rem_mean - q.eps_rem_min, 0, None), np.clip(q.eps_rem_max - q.eps_rem_mean, 0, None)], label="remaining, realised")
        ax.bar(xx - 0.1, q.eps_rem_guar, 0.19, color=PAL[2], label="remaining, guaranteed")
        ax.bar(xx + 0.1, q.eps_del_mean, 0.19, color=PAL[1], yerr=[np.clip(q.eps_del_mean - q.eps_del_min, 0, None), np.clip(q.eps_del_max - q.eps_del_mean, 0, None)], label="worst deleted, realised")
        ax.bar(xx + 0.3, q.eps_del_guar, 0.19, color=PAL[3], label="worst deleted, guaranteed")
        ax.set_xticks(xx); ax.set_xticklabels([s.split(" ")[0] for s in keep_s]); ax.set_ylabel("eps after 30 requests")
    axs[0, 0].legend(frameon=False, fontsize=7); axs[1, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("(c) Real-MST streams, adult, 6 seeds", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_c_streams6.png"), dpi=150); plt.close(fig)

    # ---------------- integrity
    after = os.path.join(OUT, "hashes_after.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "b4_hashes.py"), after], check=True, capture_output=True)
    hb, ha = json.load(open(os.path.join(OUT, "hashes_before.json"))), json.load(open(after))
    grps = ("pilot_v1", "pilot_v2", "pilot_v3", "campaign_b1", "campaign_b2", "campaign_b3", "code", "data", "third_party")
    same = {k: hb[k] == ha[k] for k in grps}
    b3h = json.load(open(os.path.join(ROOT, "results", "campaign_b3", "hashes_after.json")))
    vs_b3 = {k: all(hb[k].get(f) == h for f, h in b3h[k].items()) for k in ("data", "third_party")}
    ncache = len(os.listdir(os.path.join(OUT, "cache")))
    csize = sum(os.path.getsize(os.path.join(OUT, "cache", f)) for f in os.listdir(os.path.join(OUT, "cache"))) / 2 ** 20

    def md(df, fl=3):
        d = df.copy()
        for c in d.columns:
            if d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{fl}f}")
        return "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n" + \
            "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values)
    L = ["# dpdel campaign block 4 (final mop-up)", "",
         f"Command `python experiments/run_campaign_b4.py`, report `python experiments/report_b4.py`. Interpreter {meta['interpreter']} "
         f"(Python {meta['python']}), priority {meta['priority']}, threads 1, no multiprocessing, no GPU, no network. "
         f"Total **{meta['total_min']:.2f} min** (target 35, cap 45).", "",
         "## Minutes per stage", "", md(pd.DataFrame([dict(stage=k, minutes=v) for k, v in meta["stage_min"].items()]), 2), "",
         "Reductions: " + ("; ".join(meta["reductions"]) if meta["reductions"] else "none"), "",
         "Tests: " + "; ".join(f"{t['checkpoint']}: {t['result'].strip()}" for t in meta["tests"]) +
         ". New tests (tests/test_b4.py): (1) targets_per_trial = 1 reproduces block 3's census ε=1 seed 0 trial 0 values "
         "exactly — REGEN pick_rem1 0.20, pick_rem2 0.45 (and OURS-λ\\*_PB 0.65); (2) D_null excludes the trial's targets and has "
         "n − targets_per_trial records; (3) toy null-control pick within 0.5 ± 0.03 over 200 repetitions.", "",
         "## Integrity", "", "- byte-identical before/after: " + ", ".join(f"{k} **{v}**" for k, v in same.items()),
         f"- re-verified against the block 3 record before the run: data {vs_b3['data']}, Private-PGM {vs_b3['third_party']}",
         "- file counts: " + ", ".join(f"{k} {len(hb[k])}" for k in hb), "- full SHA-256 lists in `hashes_before.json` / `hashes_after.json`", "",
         "| file | sha256 (before = after) |", "|---|---|"]
    for grp in ("pilot_v1", "pilot_v2", "pilot_v3", "data"):
        for f, h in hb[grp].items():
            L.append(f"| {f} | {h}{'' if ha[grp].get(f) == h else ' **CHANGED**'} |")
    for grp in ("campaign_b1", "campaign_b2", "campaign_b3"):
        L.append(f"| results/{grp}/ ({len(hb[grp])} files incl. cache) | all equal: {same[grp]} |")
    L += ["", "## Implementation notes", "",
          "- `dpdel/b4.py` adds multi-target A-REM and the null control on top of the unchanged `dpdel/privbayes.py`. The "
          "RNG scheme extends block 3's, so target 0 of each trial is block 3's target with block 3's decoys. Extra targets "
          "are drawn uniformly from D \\ {x, r0}, each with its own 20 holdout decoys.",
          "- Null control: one release on D_null = D \\ {the trial's targets}, attacked with the one-release A-REM. The "
          "attacker's background is 'every record except the target' of that release, i.e. D_null itself, so the residual "
          "is pure noise and the expected pick is exactly 0.5. It therefore checks the attack's symmetry and the "
          "decoy/tie handling.",
          "- Stages 1 and 4 need only the noisy measurements. No PrivBayes rows are sampled, and the cache holds the seeds "
          "and target/decoy indices (`cache/pb_arem_index.jsonl`) from which every measurement regenerates exactly. "
          f"Real-MST releases (Stages 2–3) are cached as in block 3: {ncache} files, {csize:.0f} MB.",
          "- Stage 2 and 3 seeding: block 2's frontier scheme; streams use base [95, s, ε, ·], requests [95, ε, 9, s] and "
          "strategy streams [95, ε, 10/20 + i, u, s] (block 3's seed 0 used the same layout without the trailing s). REGEN "
          "rows at (ii)'s batches come from the same fit with stream [95, ε, 30, u, s].", "",
          "## B4-1 census PrivBayes A-REM", "", md(ASd, 4), "",
          "Readings: " + "; ".join(f"ε={e:g}: {r}" for e, r in readings.items()), "",
          "## B4-2 frontier at 6 seeds", "", md(FR, 3), "",
          "## B4-3 streams at 6 seeds", "", md(SS, 3), "",
          "## B4-4 PrivBayes A-REM gains at ε=4", "", md(PG, 4), "",
          "## summary.csv", "", md(SM, 4), ""]
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(L))
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 160)
    print("=== summary.csv ===")
    print(SM.round(4).to_string(index=False))
    print("\n=== arem_census_summary.csv ===")
    print(ASd.round(4).to_string(index=False))
    print("\nintegrity", same, "vs block3", vs_b3)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "campaign_b4"))
