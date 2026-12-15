"""Campaign block 5b report (CSV + README only). Pools Stage 4 with campaign_b5 seeds 0-1. Usage: python experiments/report_b5b.py"""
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

OUT = os.path.join(ROOT, "results", "campaign_b5b")
B5 = os.path.join(ROOT, "results", "campaign_b5")
RNG, NB = 20261205, 10000
CFG = {"REGEN": "I", "OURS-1": "I", "AR-lamK": "AR", "OPT-Sigma": "OPT"}


def sm(df, cond, col):
    d = df
    for k, v in cond.items():
        d = d[d[k] == v]
    return d.groupby("seed")[col].mean()


def ratio(num, den, level=0.90):
    num, den = np.asarray(num, float), np.asarray(den, float)
    k = len(num)
    idx = np.random.default_rng(RNG).integers(0, k, size=(NB, k))
    rb = num[idx].mean(1) / den[idx].mean(1)
    return float(num.mean() / den.mean()), float(np.quantile(rb, 0.05)), float(np.quantile(rb, 0.95)), k


def md(df, fl=3):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{fl}f}")
    return "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values)


def main():
    meta = json.load(open(os.path.join(OUT, "run_meta.json")))
    S = []

    def add(section, metric, value, lo=np.nan, hi=np.nan, k=np.nan, eps=np.nan, method="", note=""):
        S.append(dict(section=section, eps=eps, method=method, metric=metric, value=value, ci90_lo=lo, ci90_hi=hi, k=k, note=note))

    det = meta["determinism"]
    add("determinism", "OPT-Sigma release-10 cumulative churn, seed 0 eps 1 (b5b vs b5)", det["opt_release10_cum_churn_new"],
        note=f"b5 {det['opt_release10_cum_churn_b5']}; equal={det['opt_cum_equal']}; t=10 picks identical={det['opt_t10_picks_identical']} "
             f"({det['opt_t10_targets']} targets); all release rows identical={det['release_rows_identical_all_methods']}; all {det['arem_rows_compared']} A-REM picks identical={det['arem_picks_identical_all']}")
    # ---------------- pooled Stage 4
    L = pd.concat([pd.read_csv(os.path.join(B5, "longhorizon_releases.csv")).assign(block="b5"),
                   pd.read_csv(os.path.join(OUT, "longhorizon_releases.csv")).assign(block="b5b")], ignore_index=True)
    a5 = pd.read_csv(os.path.join(B5, "arem_k_targets.csv"), keep_default_na=False)
    a5["kind"] = a5["kind"].replace({"null": "null_control"})
    for c in ("rho_t_u", "ceil_gauss", "ceil_rig"):
        a5[c] = pd.to_numeric(a5[c], errors="coerce")
    A = pd.concat([a5.assign(block="b5"), pd.read_csv(os.path.join(OUT, "arem_k_targets.csv"), keep_default_na=False).assign(block="b5b")],
                  ignore_index=True)
    for c in ("rho_t_u", "ceil_gauss", "ceil_rig", "pick"):
        A[c] = pd.to_numeric(A[c], errors="coerce")
    K = int(L.t.max())
    KS = int(L.seed.nunique())
    lh = []
    for (e, meth), q in L.groupby(["eps", "method"]):
        fin = q[q.t == K]
        upd = q[q.t >= 1].groupby("seed").update_churn.mean()
        row = dict(eps=e, method=meth, seeds=int(fin.seed.nunique()), cum_churn=fin.cum_churn.mean(), cum_min=fin.cum_churn.min(),
                   cum_max=fin.cum_churn.max(), update_churn=upd.mean(), update_min=upd.min(), update_max=upd.max(),
                   pfr_lr=q[q.t >= 1].groupby("seed").pfr_lr.mean().mean(), pd_lr=q[q.t >= 1].groupby("seed").pd_lr.mean().mean(),
                   worst_loss_rho=q.worst_loss_rho.iloc[0], worst_eps=q.worst_eps.iloc[0], marg_tv=fin.marg_tv.mean(), tstr=fin.tstr_acc.mean())
        for col, mar in (("marg_tv", 0.005), ("tstr_acc", 0.01)):
            ref = L[(L.eps == e) & (L.method == "REGEN") & (L.t == K)].set_index("seed")[col]
            d = (fin.set_index("seed")[col] - ref).dropna()
            t_ = b3.tost_label(d.values, mar)
            row[f"tost_{col}"] = t_["label"] if meth != "REGEN" else "(reference)"
            row[f"tost_{col}_ci"] = f"[{t_['ci90_lo']:+.4f},{t_['ci90_hi']:+.4f}]" if meth != "REGEN" else ""
        lh.append(row)
        add(f"B5b-4 long horizon (k={KS})", f"{meth}: cumulative churn after {K}", row["cum_churn"], row["cum_min"], row["cum_max"], row["seeds"], e, meth,
            note=f"(CI cols = seed range) per-update {row['update_churn']:.3f} [{row['update_min']:.3f},{row['update_max']:.3f}]; PFR {row['pfr_lr']:.4f}; "
                 f"worst loss {row['worst_loss_rho']:.3f} rho (eps {row['worst_eps']:.2f}); TOST mTV {row['tost_marg_tv']}, TSTR {row['tost_tstr_acc']}")
    LS = pd.DataFrame(lh)
    LS.to_csv(os.path.join(OUT, "longhorizon_summary_pooled.csv"), index=False)
    ak = []
    for (e, cfg, kind, t), q in A.groupby(["eps", "config", "kind", "t"]):
        s_ = q.groupby("seed").pick.mean()
        m, se, lo, hi, k = b3.ci_t(s_.values)
        ak.append(dict(eps=e, config=cfg, kind=kind, t=t, pick=m, se_seed=se, se_target=q.pick.std(ddof=1) / np.sqrt(len(q)), seeds=k,
                       targets=len(q), ceil_gauss=q.ceil_gauss.mean(), ceil_rig=q.ceil_rig.mean(), rho_t_u=q.rho_t_u.mean()))
    AKS = pd.DataFrame(ak)
    AKS.to_csv(os.path.join(OUT, "arem_k_summary_pooled.csv"), index=False)
    M = A[(A.kind == "member") & (A.t == K)]
    piv = M.pivot_table(index=["eps", "seed", "target"], columns="config", values="pick").reset_index()
    for e in sorted(piv.eps.unique()):
        p = piv[piv.eps == e]
        for a, b, lab in (("AR", "I", "AR-lamK - REGEN"), ("OPT", "I", "OPT-Sigma - REGEN"), ("OPT", "AR", "OPT-Sigma - AR-lamK")):
            d = (p[a] - p[b]).groupby(p.seed).mean()
            m, se, lo, hi, k = b3.ci_t(d.values)
            label = "lower" if hi < 0 else ("higher" if lo > 0 else "inconclusive")
            add(f"B5b-4 A-REM t=10 (paired, k={KS})", lab, m, lo, hi, k, e, note=f"{label}; seed SE {se:.4f}")
        for cfg in ("I", "AR", "OPT"):
            z = AKS[(AKS.eps == e) & (AKS.config == cfg) & (AKS.t == K)]
            mem, nul = z[z.kind == "member"].iloc[0], z[z.kind == "null_control"].iloc[0]
            add(f"B5b-4 A-REM t=10 (paired, k={KS})", f"{cfg} pick at t={K}", mem.pick, mem.pick - 2 * mem.se_seed, mem.pick + 2 * mem.se_seed, mem.seeds, e,
                note=f"target SE {mem.se_target:.4f}; ceilings gauss {mem.ceil_gauss:.3f} rig {mem.ceil_rig:.3f}; null control {nul.pick:.3f} (target SE {nul.se_target:.3f}) (CI = +-2 seed SE)")
    # ---------------- Stage 3 at eps = 4
    P = pd.read_csv(os.path.join(OUT, "persistence_trials_eps4.csv"))
    ps, reg, cellv = [], [], []
    for (n, kap), q in P.groupby(["n", "kappa"]):
        r, lo, hi, k = ratio(sm(q, dict(method="REGEN"), "churn_multiset").values, sm(q, dict(method="OURS-1"), "churn_multiset").values)
        row = dict(eps=4.0, n=n, kappa=kap, realised_kappa=q.realised_kappa.mean(), seeds=k, regen_churn=q[q.method == "REGEN"].churn_multiset.mean(),
                   ours1_churn=q[q.method == "OURS-1"].churn_multiset.mean(), ratio=r, lo=lo, hi=hi, tv=q[q.method == "OURS-1"].tv.mean())
        if (q.method == "OURS-0.5").any():
            r5, lo5, hi5, _ = ratio(sm(q, dict(method="OURS-0.5"), "churn_multiset").values, sm(q, dict(method="OURS-1"), "churn_multiset").values)
            row.update(ours05_over_ours1=r5, lo05=lo5, hi05=hi5)
            add("B5b-3 persistence eps=4", f"OURS-0.5/OURS-1 n=10000 kappa={kap}", r5, lo5, hi5, k, 4.0)
        ps.append(row)
        cellv.append((n, kap, r))
        add("B5b-3 persistence eps=4", f"REGEN/OURS-1 n={n} kappa={kap}", r, lo, hi, k, 4.0)
    cv = pd.DataFrame(cellv, columns=["n", "kappa", "ratio"])
    for n, q in cv.groupby("n"):
        rs = stats.spearmanr(q.ratio, q.kappa)
        reg.append(dict(eps=4.0, model=f"Spearman(ratio, kappa) n={n}", coef=rs.statistic, se=np.nan, p=rs.pvalue, r2=np.nan))
        add("B5b-3 persistence eps=4", f"Spearman(ratio, kappa) n={n}", rs.statistic, eps=4.0, note=f"p={rs.pvalue:.4f}")
    ln = np.log10(cv.n.values)
    Xd = np.column_stack([np.ones(len(cv)), cv.kappa, ln, cv.kappa * ln])
    y = np.log(cv.ratio.values)
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    res = y - Xd @ beta
    dof = len(y) - Xd.shape[1]
    se = np.sqrt(np.diag(res @ res / dof * np.linalg.inv(Xd.T @ Xd)))
    r2 = 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))
    for nm, b_, s_ in zip(("intercept", "kappa", "log10 n", "kappa x log10 n"), beta, se):
        p_ = 2 * (1 - stats.t.cdf(abs(b_ / s_), dof))
        reg.append(dict(eps=4.0, model=f"OLS log(ratio) ~ kappa + log10 n + kappa*log10 n: {nm}", coef=b_, se=s_, p=p_, r2=r2))
        add("B5b-3 persistence eps=4", f"OLS log(ratio): {nm}", b_, b_ - 1.645 * s_, b_ + 1.645 * s_, len(y), 4.0, note=f"SE {s_:.4f}; p {p_:.4f}; R2 {r2:.3f}")
    o = P[P.method == "OURS-1"]
    dev = np.abs(o.churn_multiset - o.tv)
    cr = np.corrcoef(o.churn_multiset, o.tv)[0, 1]
    reg.append(dict(eps=4.0, model="T4: mean |churn - N*TV|/N (OURS-1)", coef=dev.mean(), se=dev.std() / np.sqrt(len(dev)), p=np.nan, r2=cr ** 2))
    add("B5b-3 persistence eps=4", "T4: mean |churn - N*TV|/N (OURS-1)", dev.mean(), eps=4.0, note=f"corr(churn, TV) = {cr:.4f}")
    pd.DataFrame(ps).to_csv(os.path.join(OUT, "persistence_summary_eps4.csv"), index=False)
    pd.DataFrame(reg).to_csv(os.path.join(OUT, "persistence_regression_eps4.csv"), index=False)
    SM = pd.DataFrame(S)
    SM.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    # ---------------- integrity + README
    after = os.path.join(OUT, "hashes_after.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "b5b_hashes.py"), after], check=True, capture_output=True)
    hb, ha = json.load(open(os.path.join(OUT, "hashes_before.json"))), json.load(open(after))
    same = {k: hb[k] == ha[k] for k in hb}
    R = ["# dpdel campaign block 5b — optional top-up (Stage 4 seeds 2–4, Stage 3 at ε = 4)", "",
         f"Command `python experiments/run_campaign_b5b.py`, report `python experiments/report_b5b.py`. Block 5's code is re-used unchanged: "
         "`run_campaign_b5.stage4` and `stage3` are imported with DPDEL_OUT pointing at results/campaign_b5b, so nothing is written into "
         "campaign_b5. Same interpreter, threads 1, BELOW_NORMAL priority, no multiprocessing, GPU or network, no figures. "
         f"Total **{meta['total_min']:.2f} min** (target 35, cap 45).", "",
         "## Minutes per stage", "", md(pd.DataFrame([dict(stage=k, minutes=v) for k, v in meta["stage_min"].items()]), 2), "",
         "Reductions: " + ("; ".join(meta["reductions"]) if meta["reductions"] else "none"), "",
         f"Stage 4 seeds run: {meta['s4_seeds_run']}; Stage 3 n: {meta['s3_n']}. Tests: " + "; ".join(f"{t['checkpoint']}: {t['result'].strip()}" for t in meta["tests"]) +
         f". Coupling: {meta['exhaustions_total']} exhaustions in {meta['couplings']} couplings (max proposals per replaced row {meta['max_proposals_per_row']}).", "",
         "## Determinism test", "",
         f"Block 5's unchanged stage4 was re-run for seed 0, ε = 1 (all four methods, PI decision). OPT-Σ release-10 cumulative churn: "
         f"{det['opt_release10_cum_churn_new']!r} vs block 5 {det['opt_release10_cum_churn_b5']!r} — equal: **{det['opt_cum_equal']}**. The t = 10 "
         f"A-REM picks of OPT-Σ ({det['opt_t10_targets']} targets) are identical: **{det['opt_t10_picks_identical']}**. Every release row of all "
         f"four methods is identical: **{det['release_rows_identical_all_methods']}**; all {det['arem_rows_compared']} A-REM picks (every config, t "
         f"and the null control) are identical: **{det['arem_picks_identical_all']}**. The release-row comparison is exact (atol 0). The test's "
         "cache files are in cache/ under the seed-0 IDs.", "",
         "## Integrity", "", "- byte-identical before/after: " + ", ".join(f"{k} **{v}**" for k, v in same.items()),
         "- file counts: " + ", ".join(f"{k} {len(hb[k])}" for k in hb), "- full SHA-256 lists in `hashes_before.json` / `hashes_after.json`", "",
         "| file | sha256 (before = after) |", "|---|---|"]
    for grp in ("pilot_v1", "pilot_v2", "pilot_v3", "data"):
        for f, h in hb[grp].items():
            R.append(f"| {f} | {h}{'' if ha[grp].get(f) == h else ' **CHANGED**'} |")
    for grp in ("campaign_b1", "campaign_b2", "campaign_b3", "campaign_b4", "campaign_b5"):
        R.append(f"| results/{grp}/ ({len(hb[grp])} files incl. cache) | all equal: {same[grp]} |")
    R += ["", f"## B5b-4 long horizon, pooled seeds {sorted(L.seed.unique())} (k = {L.seed.nunique()})", "", md(LS, 4), "", "### A-REM over releases (pooled)", "", md(AKS, 3), "",
          "## B5b-3 persistence at ε = 4", "", md(pd.DataFrame(ps), 3), "", md(pd.DataFrame(reg), 4), "",
          "## summary.csv", "", md(SM, 4), ""]
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(R))
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 200)
    print(SM.round(4).to_string(index=False))
    print("integrity", same)


if __name__ == "__main__":
    main()
