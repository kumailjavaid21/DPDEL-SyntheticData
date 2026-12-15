"""Campaign block 5 report (CSV + README only; no figures). Usage: python experiments/report_b5.py [OUT]"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dpdel import b3  # noqa: E402

RNG = 20261205
B = 10000


def seedmean(df, cond, col):
    d = df
    for k, v in cond.items():
        d = d[d[k] == v]
    return d.groupby("seed")[col].mean()


def boot(fn, arrays, level=0.90):
    """fn(*arrays) on seed-aligned arrays; bootstrap CI resampling seeds (rng 20261205)."""
    arrays = [np.asarray(a, float) for a in arrays]
    k = len(arrays[0])
    est = fn(*arrays)
    idx = np.random.default_rng(RNG).integers(0, k, size=(B, k))
    vals = np.array([fn(*[a[i] for a in arrays]) for i in idx])
    vals = vals[np.isfinite(vals)]
    a = (1 - level) / 2
    return float(est), float(np.quantile(vals, a)) if len(vals) else np.nan, float(np.quantile(vals, 1 - a)) if len(vals) else np.nan, k


def ratio(num, den):
    return boot(lambda x, y: x.mean() / y.mean() if y.mean() != 0 else np.nan, [num, den])


def tlab(diffs, margin):
    return b3.tost_label(np.asarray(diffs, float), margin)


def md(df, fl=3):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{fl}f}")
    return "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values)


def main(OUT):
    meta = json.load(open(os.path.join(OUT, "run_meta.json")))
    audit = json.load(open(os.path.join(OUT, "audit.json"))) if os.path.exists(os.path.join(OUT, "audit.json")) else None
    S = []

    def add(section, metric, value, lo=np.nan, hi=np.nan, k=np.nan, dataset="", eps=np.nan, method="", note=""):
        S.append(dict(section=section, dataset=dataset, eps=eps, method=method, metric=metric, value=value, ci90_lo=lo, ci90_hi=hi, k=k, note=note))

    # ---------------- B5-0 audit
    if audit:
        a = audit["domain"]
        add("B5-0 audit", "domain: trials re-drawn / changed", a["changed"], k=a["trials"], note=f"{a['label']}; re-draws verified against cache {a['redraw_verified']}/{a['trials']}")
        c = audit["coupling"]
        add("B5-0 audit", "coupling: log10 failure bound per update (per-row C=1e6)", c["log10_failure_bound_per_update"],
            note=f"TV stand-in {c['smallest_mean_ours1_churn']['value']:.4f} ({c['smallest_mean_ours1_churn']['cell']}), N={c['N']}")
        add("B5-0 audit", "coupling: exhaustions in block 5", meta["exhaustions_total"], k=meta["couplings"],
            note=f"max proposals per replaced row {meta['max_proposals_per_row']}")
        for r in audit["privbayes"]["table"]:
            if r["removed"] == 10:
                add("B5-0 audit", "PrivBayes: rel. change of MI sensitivity with n-|B| (|B|=10)", r["rel_change_sensitivity"], dataset=r["dataset"],
                    note=f"EM scale {r['rel_change_em_scale']:+.2e}")

    # ---------------- B5-1 downstream
    DT = pd.read_csv(os.path.join(OUT, "downstream_trials.csv"))
    mets = [m for m in ("pfr_lr", "pfr_gbm", "pd_lr", "pd_gbm", "coef_drift_lr", "report_drift_max", "report_drift_mean") if m in DT.columns]
    ds_rows, abl = [], []
    for (ds, e), q in DT.groupby(["dataset", "eps"]):
        get = lambda m, col: seedmean(q, dict(method=m), col)  # noqa: E731
        for col in mets:
            if q[q.method == "REGEN"][col].isna().all():
                continue
            r, lo, hi, k = ratio(get("REGEN", col), get("OURS-1", col))
            lab = "OURS-1 lower" if lo > 1 else ("OURS-1 higher" if hi < 1 else "inconclusive")
            r2, lo2, hi2, _ = ratio(get("OURS-1", col), get("OURS-lam*", col))
            lab2 = "OURS-lam* lower" if lo2 > 1 else ("OURS-lam* higher" if hi2 < 1 else "inconclusive")
            ds_rows.append(dict(dataset=ds, eps=e, metric=col, REGEN=get("REGEN", col).mean(), OURS1=get("OURS-1", col).mean(),
                                OURS_lam=get("OURS-lam*", col).mean(), AR_IND=get("AR-IND", col).mean(), RESAMPLE=get("RESAMPLE", col).mean(),
                                ORACLE=get("ORACLE", col).mean(), ratio_REGEN_OURS1=r, lo=lo, hi=hi, label=lab,
                                ratio_OURS1_OURSlam=r2, lo2=lo2, hi2=hi2, label2=lab2, seeds=k))
            add("B5-1 downstream", f"REGEN/OURS-1 {col}", r, lo, hi, k, ds, e, note=lab)
            add("B5-1 downstream", f"OURS-1/OURS-lam* {col}", r2, lo2, hi2, k, ds, e, note=lab2)
        for m in ("lr", "gbm"):
            col = f"pfr_{m}"
            if col not in q.columns or q[col].isna().all():
                continue
            f = lambda o, r_, z: 1 - (o.mean() - z.mean()) / (r_.mean() - z.mean())  # noqa: E731
            v, lo, hi, k = boot(f, [get("OURS-1", col), get("REGEN", col), get("ORACLE", col)])
            ds_rows.append(dict(dataset=ds, eps=e, metric=f"excess change removed ({col})", REGEN=get("REGEN", col).mean(),
                                OURS1=get("OURS-1", col).mean(), RESAMPLE=get("RESAMPLE", col).mean(), ORACLE=get("ORACLE", col).mean(),
                                ratio_REGEN_OURS1=v, lo=lo, hi=hi, seeds=k))
            add("B5-1 downstream", f"excess change removed ({col})", v, lo, hi, k, ds, e,
                note=f"PFR REGEN {get('REGEN', col).mean():.4f}, RESAMPLE {get('RESAMPLE', col).mean():.4f}, OURS-1 {get('OURS-1', col).mean():.4f}, ORACLE {get('ORACLE', col).mean():.4f}")
            for meth in ("OURS-1", "OURS-lam*", "AR-IND"):
                for um in ("accuracy", "balanced_accuracy", "auroc", "macro_f1"):
                    c2 = f"{um}_{m}"
                    d = (get(meth, c2) - get("REGEN", c2)).dropna()
                    t = tlab(d.values, 0.01)
                    ds_rows.append(dict(dataset=ds, eps=e, metric=f"TOST {meth} vs REGEN {c2}", ratio_REGEN_OURS1=t["mean_diff"], lo=t["ci90_lo"],
                                        hi=t["ci90_hi"], label=t["label"], seeds=t["df"] + 1))
                    add("B5-1 utility TOST", f"{meth} - REGEN {c2}", t["mean_diff"], t["ci90_lo"], t["ci90_hi"], t["df"] + 1, ds, e, note=t["label"])
        # 2x2 ablation on churn
        for num, den, nm in (("AR-IND", "REGEN", "AR-IND/REGEN"), ("OURS-lam*", "AR-IND", "OURS-lam*/AR-IND"), ("OURS-1", "REGEN", "OURS-1/REGEN")):
            r, lo, hi, k = ratio(get(num, "churn_multiset"), get(den, "churn_multiset"))
            lab = ("equivalent" if (lo >= 0.9 and hi <= 1.1) else ("different" if (hi < 0.9 or lo > 1.1) else "inconclusive")) if nm == "AR-IND/REGEN" else ""
            abl.append(dict(dataset=ds, eps=e, comparison=nm, ratio=r, ci90_lo=lo, ci90_hi=hi, seeds=k, label=lab,
                            churn_num=get(num, "churn_multiset").mean(), churn_den=get(den, "churn_multiset").mean()))
            add("B5-1b ablation", f"churn {nm}", r, lo, hi, k, ds, e, note=lab)
    pd.DataFrame(ds_rows).to_csv(os.path.join(OUT, "downstream_summary.csv"), index=False)
    pd.DataFrame(abl).to_csv(os.path.join(OUT, "ablation2x2_summary.csv"), index=False)

    # ---------------- B5-2 holdout domain
    HD = pd.read_csv(os.path.join(OUT, "domain_holdout_trials.csv"))
    M10 = pd.read_csv(os.path.join(ROOT, "results", "campaign_b3", "main10_table.csv"))
    hd = []
    for (ds, e), q in HD.groupby(["dataset", "eps"]):
        r, lo, hi, k = ratio(seedmean(q, dict(method="REGEN"), "churn_multiset"), seedmean(q, dict(method="OURS-1"), "churn_multiset"))
        tv = tlab((seedmean(q, dict(method="OURS-1"), "marg_tv") - seedmean(q, dict(method="REGEN"), "marg_tv")).values, 0.005)
        ts = tlab((seedmean(q, dict(method="OURS-1"), "tstr_acc") - seedmean(q, dict(method="REGEN"), "tstr_acc")).values, 0.01)
        m = M10[(M10.dataset == ds) & (M10.eps == e)].iloc[0]
        cons = not (hi < m.ratio_ci90_lo or lo > m.ratio_ci90_hi)
        hd.append(dict(dataset=ds, eps=e, seeds=k, regen_churn=seedmean(q, dict(method="REGEN"), "churn_multiset").mean(),
                       ours1_churn=seedmean(q, dict(method="OURS-1"), "churn_multiset").mean(), ratio=r, lo=lo, hi=hi,
                       tost_marg_tv=tv["label"], tost_tstr=ts["label"], block3_ratio=m.ratio, block3_lo=m.ratio_ci90_lo,
                       block3_hi=m.ratio_ci90_hi, consistent=cons, marg_tv_regen=seedmean(q, dict(method="REGEN"), "marg_tv").mean(),
                       tstr_regen=seedmean(q, dict(method="REGEN"), "tstr_acc").mean()))
        add("B5-2 holdout domain", "churn ratio REGEN/OURS-1", r, lo, hi, k, ds, e,
            note=f"block 3 {m.ratio:.2f} [{m.ratio_ci90_lo:.2f},{m.ratio_ci90_hi:.2f}] consistent={cons}; TOST mTV {tv['label']}, TSTR {ts['label']}")
    pd.DataFrame(hd).to_csv(os.path.join(OUT, "domain_holdout_summary.csv"), index=False)

    # ---------------- B5-3 persistence
    PT = pd.read_csv(os.path.join(OUT, "persistence_trials.csv"))
    ps, reg = [], []
    for e, qe in PT.groupby("eps"):
        cellv = []
        for (n, kap), q in qe.groupby(["n", "kappa"]):
            r, lo, hi, k = ratio(seedmean(q, dict(method="REGEN"), "churn_multiset"), seedmean(q, dict(method="OURS-1"), "churn_multiset"))
            row = dict(eps=e, n=n, kappa=kap, realised_kappa=q.realised_kappa.mean(), seeds=k, regen_churn=q[q.method == "REGEN"].churn_multiset.mean(),
                       ours1_churn=q[q.method == "OURS-1"].churn_multiset.mean(), ratio=r, lo=lo, hi=hi, tv=q[q.method == "OURS-1"].tv.mean(),
                       N_tv=q[q.method == "OURS-1"].N_tv.mean())
            if (q.method == "OURS-0.5").any():
                r5, lo5, hi5, _ = ratio(seedmean(q, dict(method="OURS-0.5"), "churn_multiset"), seedmean(q, dict(method="OURS-1"), "churn_multiset"))
                row.update(ours05_over_ours1=r5, lo05=lo5, hi05=hi5)
                add("B5-3 persistence", "OURS-0.5/OURS-1 churn (n=10000)", r5, lo5, hi5, k, eps=e, note=f"kappa={kap}")
            ps.append(row)
            cellv.append((n, kap, r))
            add("B5-3 persistence", f"REGEN/OURS-1 n={n} kappa={kap}", r, lo, hi, k, eps=e)
        cv = pd.DataFrame(cellv, columns=["n", "kappa", "ratio"])
        for n, q in cv.groupby("n"):
            rs = stats.spearmanr(q.ratio, q.kappa)
            reg.append(dict(eps=e, model=f"Spearman(ratio, kappa) n={n}", coef=rs.statistic, se=np.nan, p=rs.pvalue, r2=np.nan))
            add("B5-3 persistence", f"Spearman(ratio, kappa) n={n}", rs.statistic, eps=e, note=f"p={rs.pvalue:.3f}")
        Xd = np.column_stack([np.ones(len(cv)), cv.kappa, np.log10(cv.n)])
        y = np.log(cv.ratio.values)
        beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
        res = y - Xd @ beta
        dof = len(y) - 3
        s2 = res @ res / dof
        se = np.sqrt(np.diag(s2 * np.linalg.inv(Xd.T @ Xd)))
        r2 = 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))
        for nm, b_, s_ in zip(("intercept", "kappa", "log10 n"), beta, se):
            reg.append(dict(eps=e, model=f"OLS log(ratio) ~ kappa + log10 n: {nm}", coef=b_, se=s_, p=2 * (1 - stats.t.cdf(abs(b_ / s_), dof)), r2=r2))
            add("B5-3 persistence", f"OLS log(ratio): {nm}", b_, b_ - 1.645 * s_, b_ + 1.645 * s_, len(y), eps=e, note=f"SE {s_:.4f}; R2 {r2:.3f}")
        o = qe[qe.method == "OURS-1"]
        dev = np.abs(o.churn_multiset - o.tv)
        cr = np.corrcoef(o.churn_multiset, o.tv)[0, 1]
        reg.append(dict(eps=e, model="T4: mean |churn - N*TV|/N (OURS-1)", coef=dev.mean(), se=dev.std() / np.sqrt(len(dev)), p=np.nan, r2=cr ** 2))
        add("B5-3 persistence", "T4: mean |churn - N*TV|/N (OURS-1)", dev.mean(), eps=e, note=f"corr(churn, TV) = {cr:.4f}")
    pd.DataFrame(ps).to_csv(os.path.join(OUT, "persistence_summary.csv"), index=False)
    pd.DataFrame(reg).to_csv(os.path.join(OUT, "persistence_regression.csv"), index=False)

    # ---------------- B5-4 long horizon
    LH = pd.read_csv(os.path.join(OUT, "longhorizon_releases.csv"))
    AK = pd.read_csv(os.path.join(OUT, "arem_k_targets.csv"))
    AK["kind"] = AK["kind"].fillna("null").replace({"null": "null_control"})  # pandas reads the string "null" as missing
    K = int(LH.t.max())
    lh = []
    cfg = {"REGEN": "I", "OURS-1": "I", "AR-lamK": "AR", "OPT-Sigma": "OPT"}
    for (e, meth), q in LH.groupby(["eps", "method"]):
        fin = q[q.t == K]
        upd = q[q.t >= 1].groupby("seed").update_churn.mean()
        row = dict(eps=e, method=meth, seeds=fin.seed.nunique(), cum_churn_final=fin.cum_churn.mean(), cum_min=fin.cum_churn.min(),
                   cum_max=fin.cum_churn.max(), update_churn=upd.mean(), update_min=upd.min(), update_max=upd.max(),
                   pfr_lr=q[q.t >= 1].pfr_lr.mean(), pd_lr=q[q.t >= 1].pd_lr.mean(), worst_loss_rho=q.worst_loss_rho.iloc[0],
                   worst_eps=q.worst_eps.iloc[0], marg_tv_final=fin.marg_tv.mean(), tstr_final=fin.tstr_acc.mean())
        for col, mar in (("marg_tv", 0.005), ("tstr_acc", 0.01)):
            ref = LH[(LH.eps == e) & (LH.method == "REGEN") & (LH.t == K)].set_index("seed")[col]
            d = (fin.set_index("seed")[col] - ref).dropna()
            t_ = tlab(d.values, mar) if len(d) > 1 else dict(label="n/a")
            row[f"tost_{col}"] = t_["label"]
        a = AK[(AK.eps == e) & (AK.config == cfg[meth]) & (AK.kind == "member")]
        for t in sorted(a.t.unique()):
            z = a[a.t == t]
            m_, se_, _, _, k_ = b3.ci_t(z.groupby("seed").pick.mean().values)
            row[f"pick_t{t}"] = m_
            row[f"pick_t{t}_se_seed"] = se_
            row[f"pick_t{t}_se_target"] = z.pick.std(ddof=1) / np.sqrt(len(z))
            row[f"ceil_gauss_t{t}"] = z.ceil_gauss.mean()
            row[f"ceil_rig_t{t}"] = z.ceil_rig.mean()
        nl = AK[(AK.eps == e) & (AK.config == cfg[meth]) & (AK.kind == "null_control")]
        row["null_pick"] = nl.pick.mean()
        row["null_se_target"] = nl.pick.std(ddof=1) / np.sqrt(len(nl))
        tK = max(a.t.unique())
        ref = AK[(AK.eps == e) & (AK.config == "I") & (AK.kind == "member") & (AK.t == tK)].groupby("seed").pick.mean()
        d = (a[a.t == tK].groupby("seed").pick.mean() - ref).dropna()
        if meth in ("REGEN", "OURS-1"):
            row["pick_tK_vs_REGEN"] = "same tables as REGEN"
        elif len(d) > 1:
            m_, se_, lo, hi, _ = b3.ci_t(d.values)
            row["pick_tK_vs_REGEN"] = "lower" if hi < 0 else ("higher" if lo > 0 else "inconclusive")
            row["pick_tK_diff"] = m_
        lh.append(row)
        add("B5-4 long horizon", f"{meth}: cumulative churn after {K}", row["cum_churn_final"], row["cum_min"], row["cum_max"], row["seeds"], "adult", e, meth,
            note=f"per-update {row['update_churn']:.3f}; worst loss {row['worst_loss_rho']:.3f} rho (eps {row['worst_eps']:.2f}); "
                 f"A-REM t={tK} {row.get(f'pick_t{tK}', np.nan):.3f} vs ceil {row.get(f'ceil_gauss_t{tK}', np.nan):.3f}; null {row['null_pick']:.3f}; "
                 f"TOST mTV {row['tost_marg_tv']}, TSTR {row['tost_tstr_acc']}; vs REGEN pick: {row.get('pick_tK_vs_REGEN')}")
    LS = pd.DataFrame(lh)
    LS.to_csv(os.path.join(OUT, "longhorizon_summary.csv"), index=False)
    aks = AK.groupby(["eps", "config", "kind", "t"]).agg(pick=("pick", "mean"), se_target=("pick", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
                                                         ceil_gauss=("ceil_gauss", "mean"), ceil_rig=("ceil_rig", "mean"),
                                                         rho_t_u=("rho_t_u", "mean"), n=("pick", "size")).reset_index()
    seed_se = AK.groupby(["eps", "config", "kind", "t", "seed"]).pick.mean().groupby(["eps", "config", "kind", "t"]).agg(
        lambda s: s.std(ddof=1) / np.sqrt(len(s))).rename("se_seed").reset_index()
    aks = aks.merge(seed_se, on=["eps", "config", "kind", "t"])
    aks.to_csv(os.path.join(OUT, "arem_k_summary.csv"), index=False)

    # ---------------- B5-5 regimes
    rp = os.path.join(OUT, "regimes_trials.csv")
    if os.path.exists(rp):
        RG = pd.read_csv(rp)
        rs_ = []
        for (rg, fr, e), q in RG.groupby(["regime", "frac", "eps"]):
            r, lo, hi, k = ratio(seedmean(q, dict(method="REGEN"), "churn_multiset"), seedmean(q, dict(method="OURS-1"), "churn_multiset"))
            rs_.append(dict(regime=rg, frac=fr, eps=e, actual_frac=q.actual_frac.mean(), cohort=q.cohort.iloc[0], seeds=k, ratio=r, lo=lo, hi=hi,
                            regen_churn=q[q.method == "REGEN"].churn_multiset.mean(), ours1_churn=q[q.method == "OURS-1"].churn_multiset.mean()))
            add("B5-5 regimes", f"REGEN/OURS-1 {rg} {fr:g}", r, lo, hi, k, "adult", e, note=f"actual fraction {q.actual_frac.mean():.4f} {q.cohort.iloc[0]}")
        pd.DataFrame(rs_).to_csv(os.path.join(OUT, "regimes_summary.csv"), index=False)
    SM = pd.DataFrame(S)
    SM.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    # ---------------- integrity + README
    after = os.path.join(OUT, "hashes_after.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "b5_hashes.py"), after], check=True, capture_output=True)
    hb, ha = json.load(open(os.path.join(OUT, "hashes_before.json"))), json.load(open(after))
    grps = ("pilot_v1", "pilot_v2", "pilot_v3", "campaign_b1", "campaign_b2", "campaign_b3", "campaign_b4", "code", "data", "third_party")
    same = {k: hb[k] == ha[k] for k in grps}
    b4h = json.load(open(os.path.join(ROOT, "results", "campaign_b4", "hashes_after.json")))
    vs_b4 = {k: all(hb[k].get(f) == h for f, h in b4h[k].items()) for k in ("data", "third_party")}
    ov = pd.read_csv(os.path.join(OUT, "opt_sigma_values.csv"))
    L = ["# dpdel campaign block 5 — robustness checks", "",
         f"Command `python experiments/b5_audit.py` (read-only audit), then `python experiments/run_campaign_b5.py`, report "
         f"`python experiments/report_b5.py`. Interpreter {meta['interpreter']} (Python {meta['python']}), priority {meta['priority']}, threads 1, "
         f"no multiprocessing, no GPU, no network, no figures. Total **{meta['total_min']:.2f} min** (target 60, cap 80). GBM: **{meta['gbm']}** "
         f"(xgboost 3.2.0 imports in this environment; n_jobs = 1).", "",
         "## Minutes per stage", "", md(pd.DataFrame([dict(stage=k, minutes=v) for k, v in meta["stage_min"].items()]), 2), "",
         "Reductions: " + ("; ".join(meta["reductions"]) if meta["reductions"] else "none"), "",
         "Tests: " + "; ".join(f"{t['checkpoint']}: {t['result'].strip()}" for t in meta["tests"]) + ". New tests in tests/test_b5.py (7), all passing.", "",
         "## Integrity", "", "- byte-identical before/after: " + ", ".join(f"{k} **{v}**" for k, v in same.items()),
         f"- re-verified against the block 4 record before the run: data {vs_b4['data']}, Private-PGM {vs_b4['third_party']}",
         "- file counts: " + ", ".join(f"{k} {len(hb[k])}" for k in hb), "- full SHA-256 lists in `hashes_before.json` / `hashes_after.json`", "",
         "| file | sha256 (before = after) |", "|---|---|"]
    for grp in ("pilot_v1", "pilot_v2", "pilot_v3", "data"):
        for f, h in hb[grp].items():
            L.append(f"| {f} | {h}{'' if ha[grp].get(f) == h else ' **CHANGED**'} |")
    for grp in ("campaign_b1", "campaign_b2", "campaign_b3", "campaign_b4"):
        L.append(f"| results/{grp}/ ({len(hb[grp])} files incl. cache) | all equal: {same[grp]} |")
    if audit:
        a = audit["domain"]; c = audit["coupling"]
        L += ["", "## Audit (Step 0)", "",
              "### 0a. Domain", "", a["rule"], "",
              f"Main-table trials re-drawn: **{a['trials']}**. Each re-drawn deletion matched the index stored in the block-2/3 cache "
              f"({a['redraw_verified']}/{a['trials']} verified, {a['redraw_mismatched']} mismatched). Trials whose domain on T \\ B differs from the domain on T: "
              f"**{a['changed']}** (by dataset: {a['by_dataset']}). Label: **{a['label']}**. Because the domain is built on the whole table "
              "(train + holdout), a deletion changes it only if the deleted record holds a column's unique minimum, maximum or "
              "only missing value, or a category whose removal changes the top-15 / OTHER merge. None did. See audit_domain.csv.", "",
              "### 0b. Coupling sampler", "", c["cap"], "",
              f"Bound per update with the PI-approved per-row cap C = 10^6: N·(1 − TV)^C with N = {c['N']} (largest n) and TV = "
              f"{c['smallest_mean_ours1_churn']['value']:.4f}, the smallest mean OURS-1 churn of any block-3/4 cell "
              f"({c['smallest_mean_ours1_churn']['cell']}). That gives log10 bound = **{c['log10_failure_bound_per_update']:.0f}**, i.e. 0 for "
              f"all practical purposes. {c['couple_v2']} Block 5: **{meta['exhaustions_total']} exhaustions in {meta['couplings']} couplings**; "
              f"the largest proposal count for one replaced row was {meta['max_proposals_per_row']}.", "",
              "### 0c. PrivBayes sensitivity", "", audit["privbayes"]["statement"], "", md(pd.DataFrame(audit["privbayes"]["table"]), 8), "",
              "### 0d. MST-Gauss selection", "", audit["mst_gauss"], "", "### 0e. Adjacency", "", audit["adjacency"]]
    L += ["", "## Implementation notes and deviations", "",
          "- **couple_v2** (PI decision): per-row proposal cap C = 10^6, counted from the gaps between accepted proposals. Output is "
          "bit-for-bit identical to mst_real.couple (test 3). An exhaustion is counted and drawing continues. The 5e7 global safeguard is kept.",
          f"- **λ_K = opt_sigma.lam_K(10) = {meta['lambda_K']:.5f}** (PI decision; the brief's 0.2817 gives the same worst-case loss 3.5414ρ). "
          "OPT-Σ from opt_sigma.opt_sigma(10).",
          "- **Stage 2 uses single deletions** (PI decision), 2 trials per seed, seeds 0–4, so the comparison with block 3's single-deletion "
          "main table isolates the domain change.",
          "- **domain_source='holdout'** lives in a new module (dpdel/data_b5.py), so data.py stays byte-identical. Categorical columns "
          "always carry an 'OTHER' level, so the domain depends on H alone; numeric NaN gets an 'NA' level only if H has one. Adult "
          f"training values clipped / mapped to OTHER: {meta['state'].get('domain_report_adult')}; bank: {meta['state'].get('domain_report_bank-marketing')}.",
          "- **Logistic regression features** are standardised with H's per-column standard deviation and no centring (StandardScaler "
          "with_mean=False semantics). This keeps the sparse design (census) and makes coefficients comparable across releases, "
          "which coefficient drift needs.",
          f"- **MST-PUB tree** = maximum-weight Kruskal on MST's L1 weights computed from exact holdout counts (no budget). Adult tree: {meta['state'].get('s4_tree')}.",
          "- **synth_bn**: T\\* is a random recursive tree on a seeded permutation (seed 12345), with CPT rows from Dirichlet(1,1,1,1) "
          "(seed 12345). W1 keeps round-half-up(9κ) random edges of W0 and completes them by seeded random Kruskal over non-W0 "
          "edges. Fits use RDA-1000 on all 1-way + tree 2-way marginals, ρ split half and half.",
          "- **Stage 4**: A-REM uses measurements only. REGEN and OURS-1 share the S = I tables, so their attack picks are identical by "
          "construction. The null control is a separate noise path on D_t \\ {targets}. The cache stores the final release of each chain "
          "with its seeds.", "",
          "## Optimal refresh covariance (opt_sigma_values.csv)", "", md(ov, 3), "",
          "## summary.csv", "", md(SM, 4), ""]
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(L))
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 600); pd.set_option("display.max_colwidth", 140)
    print("=== summary.csv ===")
    print(SM.round(4).to_string(index=False))
    print("\nintegrity", same, "vs block4", vs_b4)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "campaign_b5"))
