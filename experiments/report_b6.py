"""Campaign block 6 report (CSV + README only, no figures). Usage: python experiments/report_b6.py
Conventions: the seed is the unit (pooled analyses: dataset x seed clusters); 90% t-CIs. Churn ratios are geometric means
of per-cluster ratios (t-CI on log ratios, exponentiated); label lower / higher / inconclusive by the CI against 1.
Utility differences (per-cluster means over releases t = 0..K): equivalent if the 90% CI lies inside +-margin
(TV 0.005; TSTR, accuracy, balanced accuracy, AUROC, macro-F1 0.01), else lower / higher if the CI excludes 0, else
inconclusive."""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.environ.get("DPDEL_OUT") or os.path.join(ROOT, "results", "campaign_b6")
MARGIN = dict(marg_tv=0.005, tv3=0.005, tstr_acc=0.01, tstr_bacc=0.01, tstr_auroc=0.01, tstr_f1=0.01, cohort_err=0.005)
COUPLED = ["OURS-1", "TREE-COUPLE", "NSR-COUPLE", "AR-COUPLE", "OPT-COUPLE", "STAB-COUPLE"]
ORDER = ["REGEN", "OURS-1", "TREE-IND", "TREE-COUPLE", "NSR-COUPLE", "AR-COUPLE", "OPT-COUPLE", "STAB-COUPLE", "ORACLE-COUPLE"]
S = []


def add(section, metric, value, lo=np.nan, hi=np.nan, k=np.nan, dataset="", eps=np.nan, method="", note=""):
    S.append(dict(section=section, dataset=dataset, eps_total=eps, method=method, metric=metric, value=value, ci90_lo=lo, ci90_hi=hi, k=k, note=note))


def ci_t(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    k = len(x)
    m = float(x.mean()) if k else np.nan
    if k < 2:
        return m, np.nan, np.nan, np.nan, k
    se = float(x.std(ddof=1) / np.sqrt(k))
    tc = stats.t.ppf(0.95, k - 1)
    return m, se, m - tc * se, m + tc * se, k


def ratio_ci(a, b):
    lr = np.log(np.asarray(a, float) / np.asarray(b, float))
    m, se, lo, hi, k = ci_t(lr)
    lab = "lower" if hi < 0 else ("higher" if lo > 0 else "inconclusive")
    return float(np.exp(m)), float(np.exp(lo)) if np.isfinite(lo) else np.nan, float(np.exp(hi)) if np.isfinite(hi) else np.nan, k, lab


def diff_label(d, margin):
    m, se, lo, hi, k = ci_t(d)
    if not np.isfinite(lo):
        lab = "n/a"
    elif lo > -margin and hi < margin:
        lab = "equivalent"
    elif hi < 0:
        lab = "lower"
    elif lo > 0:
        lab = "higher"
    else:
        lab = "inconclusive"
    return m, lo, hi, k, lab


def md(df, fl=3):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{fl}f}")
    return "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values)


def per_seed(df, K, keys):
    """Per (keys + seed + method) summaries of one trajectory set."""
    upd = df[df.t >= 1].groupby(keys + ["seed", "method"])
    allr = df.groupby(keys + ["seed", "method"])
    out = pd.DataFrame(dict(update_churn=upd.update_churn.mean(), positional_churn=upd.positional_churn.mean(),
                            pfr_lr=upd.pfr_lr.mean(), pd_lr=upd.pd_lr.mean(), pred_disp=upd.pred_disp.mean()))
    for c in ["marg_tv", "tv1", "tv2", "tv3", "tstr_acc", "tstr_bacc", "tstr_auroc", "tstr_f1"]:
        out[c] = allr[c].mean()
    fin = df[df.t == K].set_index(keys + ["seed", "method"])
    out["cum_churn_K"] = fin.cum_churn
    for c in ["c", "rho_m", "eps_m", "sigma_ratio_opt"]:
        out[c] = allr[c].first()
    out["lag1_mean"] = upd.lag1.mean()
    return out.reset_index()


def summarise(ps, keys):
    rows = []
    for g, q in ps.groupby(keys + ["method"]):
        r = dict(zip(keys + ["method"], g if isinstance(g, tuple) else (g,)))
        r["seeds"] = q.seed.nunique()
        for c in ["update_churn", "positional_churn", "cum_churn_K", "marg_tv", "tv1", "tv2", "tv3", "tstr_acc", "tstr_bacc",
                  "tstr_auroc", "tstr_f1", "pfr_lr", "pd_lr", "pred_disp"]:
            r[c] = q[c].mean()
            if c in ("update_churn", "cum_churn_K", "marg_tv", "tstr_acc"):
                r[c + "_min"], r[c + "_max"] = q[c].min(), q[c].max()
        for c in ["c", "rho_m", "eps_m", "sigma_ratio_opt", "lag1_mean"]:
            r[c] = q[c].iloc[0]
        rows.append(r)
    out = pd.DataFrame(rows)
    out["_o"] = out.method.map({m: i for i, m in enumerate(ORDER)})
    return out.sort_values(keys + ["_o"]).drop(columns="_o")


def contrasts(ps, keys, pooled_label):
    """Ratios and utility differences per (keys) and pooled over datasets (dataset x seed clusters)."""
    pairs = [(m, "REGEN") for m in ORDER if m not in ("REGEN", "ORACLE-COUPLE")] + \
            [(m, "OURS-1") for m in COUPLED if m != "OURS-1"] + \
            [("STAB-COUPLE", "AR-COUPLE"), ("STAB-COUPLE", "OPT-COUPLE"), ("TREE-COUPLE", "TREE-IND")]
    rows = []
    groups = [(g, q) for g, q in ps.groupby(keys)] + ([((pooled_label,) + (e,), q) for e, q in ps.groupby("eps_total")] if "dataset" in keys else [])
    for g, q in groups:
        g = g if isinstance(g, tuple) else (g,)
        base = dict(zip(keys, g))
        q = q.assign(cl=q.dataset + "|" + q.seed.astype(str)) if "dataset" in q else q.assign(cl=q.seed.astype(str))
        piv = {c: q.pivot_table(index="cl", columns="method", values=c) for c in ["update_churn", "cum_churn_K", "marg_tv", "tstr_acc", "tv3", "tstr_bacc", "tstr_auroc", "tstr_f1"]}
        for a, b in pairs:
            if a not in piv["update_churn"] or b not in piv["update_churn"]:
                continue
            for c in ("update_churn", "cum_churn_K"):
                x = piv[c][[a, b]].dropna()
                r, lo, hi, k, lab = ratio_ci(x[a], x[b])
                rows.append(dict(base, contrast=f"{a} / {b}", metric=c, kind="ratio", value=r, ci90_lo=lo, ci90_hi=hi, k=k, label=lab))
        for ref in ("REGEN", "OPT-COUPLE"):
            for m in ORDER:
                if m == ref or m not in piv["marg_tv"] or ref not in piv["marg_tv"]:
                    continue
                for c in ("marg_tv", "tv3", "tstr_acc", "tstr_bacc", "tstr_auroc", "tstr_f1"):
                    x = piv[c][[m, ref]].dropna()
                    mm, lo, hi, k, lab = diff_label(x[m] - x[ref], MARGIN[c])
                    rows.append(dict(base, contrast=f"{m} - {ref}", metric=c, kind="difference", value=mm, ci90_lo=lo, ci90_hi=hi, k=k, label=lab))
    return pd.DataFrame(rows)


def pareto(summ, keys):
    rows = []
    for g, q in summ.groupby(keys):
        g = g if isinstance(g, tuple) else (g,)
        for _, r in q.iterrows():
            dom = ((q.marg_tv <= r.marg_tv) & (q.update_churn <= r.update_churn) &
                   ((q.marg_tv < r.marg_tv) | (q.update_churn < r.update_churn))).any()
            rows.append(dict(zip(keys, g), method=r.method, marg_tv=r.marg_tv, update_churn=r.update_churn, pareto=not dom))
    return pd.DataFrame(rows)


def theory(summ, keys):
    rows = []
    groups = [(g, q) for g, q in summ.groupby(keys)] + [(("pooled",), summ)]
    for g, q in groups:
        g = g if isinstance(g, tuple) else (g,)
        q = q[q.method.isin(COUPLED)]
        if len(q) < 3:
            continue
        pr, ps_ = stats.pearsonr(q.update_churn, q.pred_disp), stats.spearmanr(q.update_churn, q.pred_disp)
        base = dict(zip(keys, g)) if g != ("pooled",) else {keys[0]: "pooled"}
        rows.append(dict(base, contrast="theory: corr(measured churn, predicted displacement)", metric="pearson", kind="theory",
                         value=pr.statistic, ci90_lo=np.nan, ci90_hi=np.nan, k=len(q), label=f"p={pr.pvalue:.3g}"))
        rows.append(dict(base, contrast="theory: corr(measured churn, predicted displacement)", metric="spearman", kind="theory",
                         value=ps_.statistic, ci90_lo=np.nan, ci90_hi=np.nan, k=len(q), label=f"p={ps_.pvalue:.3g}"))
        if g != ("pooled",):
            for _, r in q.iterrows():
                rows.append(dict(base, contrast=f"theory: {r.method} measured / predicted", metric="update_churn / pred_disp", kind="theory",
                                 value=r.update_churn / r.pred_disp, ci90_lo=np.nan, ci90_hi=np.nan, k=np.nan, label=""))
    return pd.DataFrame(rows)


def tree_hash(d):
    out = {}
    for r, _, fs in os.walk(os.path.join(ROOT, d)):
        if "__pycache__" in r:
            continue
        for f in sorted(fs):
            p = os.path.join(r, f)
            out[os.path.relpath(p, ROOT).replace(os.sep, "/")] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return dict(sorted(out.items()))


def hashes_after():
    G = ["pilot_v1", "pilot_v2", "pilot_v3", "campaign_b1", "campaign_b2", "campaign_b3", "campaign_b4", "campaign_b5", "campaign_b5b", "paper_tables"]
    res = {g: tree_hash("results/" + g) for g in G}
    NEW = {"dpdel/noise_designs.py", "dpdel/acs.py", "tests/test_b6.py"}
    code = {}
    for d in ("dpdel", "experiments", "tests", "scripts"):
        for k, v in tree_hash(d).items():
            if k not in NEW and not k.endswith(("run_campaign_b6.py", "report_b6.py")):
                code[k] = v
    res["code_existing"] = code
    res["data_raw"] = tree_hash("data/raw")
    res["third_party"] = {k: v for k, v in tree_hash("third_party/private-pgm").items() if "/.git/" not in k}
    return res


def main():
    meta = json.load(open(os.path.join(OUT, "run_meta.json")))
    K = meta["flags"]["A_K"]
    # ---------------- B6-A
    A = pd.read_csv(os.path.join(OUT, "budget_matched_releases.csv"), keep_default_na=False, na_values=["", "nan", "NaN"])
    psA = per_seed(A, K, ["dataset", "eps_total"])
    smA = summarise(psA, ["dataset", "eps_total"])
    smA.to_csv(os.path.join(OUT, "budget_matched_summary.csv"), index=False)
    ctA = contrasts(psA, ["dataset", "eps_total"], "pooled")
    thA = theory(smA, ["dataset", "eps_total"])
    ctA = pd.concat([ctA, thA], ignore_index=True)
    ctA.to_csv(os.path.join(OUT, "budget_matched_contrasts.csv"), index=False)
    prA = pareto(smA, ["dataset", "eps_total"])
    prA.to_csv(os.path.join(OUT, "budget_matched_pareto.csv"), index=False)
    for _, r in smA.iterrows():
        add("B6-A budget-matched", "mean per-update churn", r.update_churn, r.update_churn_min, r.update_churn_max, r.seeds, r.dataset, r.eps_total, r.method,
            note=f"cum@{K} {r.cum_churn_K:.3f}; margTV {r.marg_tv:.4f}; TV3 {r.tv3:.4f}; TSTR {r.tstr_acc:.4f}; PFR {r.pfr_lr:.4f}; c {r.c:.3f}; "
                 f"eps_m {r.eps_m:.3f}; pred disp {r.pred_disp:.3f} (CI cols = seed range)")
    for _, r in ctA[(ctA.dataset == "pooled") & (ctA.kind == "ratio") & (ctA.metric == "update_churn")].iterrows():
        add("B6-A pooled contrasts", f"{r.contrast} per-update churn", r.value, r.ci90_lo, r.ci90_hi, r.k, "pooled", r.eps_total, note=r.label)
    for _, r in ctA[(ctA.dataset == "pooled") & (ctA.kind == "difference") & ctA.metric.isin(["marg_tv", "tstr_acc"])].iterrows():
        add("B6-A pooled utility", f"{r.contrast} {r.metric}", r.value, r.ci90_lo, r.ci90_hi, r.k, "pooled", r.eps_total, note=r.label)
    for _, r in thA.iterrows():
        if r.metric in ("pearson", "spearman"):
            add("B6-A theory check", f"{r.metric}(measured churn, predicted displacement) over coupled methods", r.value, k=r.k,
                dataset=r.dataset, eps=r.get("eps_total", np.nan), note=r.label)
    for (ds, e), q in prA.groupby(["dataset", "eps_total"]):
        add("B6-A Pareto", "Pareto set (mean marginal TV x mean per-update churn)", len(q[q.pareto]), dataset=ds, eps=e,
            note=", ".join(q[q.pareto].method))
    # ---------------- B6-B
    Bf = os.path.join(OUT, "stab_check_releases.csv")
    if os.path.exists(Bf):
        B = pd.read_csv(Bf)
        a8 = A[(A.dataset == "adult") & (A.eps_total == 8) & (A.method.isin(["OPT-COUPLE", "STAB-COUPLE"]))].copy()
        a8["kappa"] = np.where(a8.method == "OPT-COUPLE", 0.0, 0.2)
        BB = pd.concat([a8, B], ignore_index=True)
        BB["method"] = "STAB(kappa=" + BB.kappa.astype(float).map(lambda v: f"{v:g}") + ")"
        psB = per_seed(BB, K, ["kappa"])
        rows = []
        for kap, q in psB.groupby("kappa"):
            rows.append(dict(kappa=kap, seeds=q.seed.nunique(), c=q.c.iloc[0], sigma_ratio_opt=q.sigma_ratio_opt.iloc[0], lag1_mean=q.lag1_mean.iloc[0],
                             pred_disp=q.pred_disp.mean(), update_churn=q.update_churn.mean(), update_churn_min=q.update_churn.min(),
                             update_churn_max=q.update_churn.max(), cum_churn_K=q.cum_churn_K.mean(), marg_tv=q.marg_tv.mean(),
                             tv3=q.tv3.mean(), tstr_acc=q.tstr_acc.mean(), measured_over_pred=q.update_churn.mean() / q.pred_disp.mean()))
        SB = pd.DataFrame(rows)
        SB.to_csv(os.path.join(OUT, "stab_check_summary.csv"), index=False)
        for _, r in SB.iterrows():
            add("B6-B STAB frontier (adult, eps_total 8)", f"kappa={r.kappa:g}: mean per-update churn", r.update_churn, r.update_churn_min, r.update_churn_max,
                r.seeds, "adult", 8, note=f"margTV {r.marg_tv:.4f}; c {r.c:.3f}; sigma ratio {r.sigma_ratio_opt:.3f}; pred disp {r.pred_disp:.3f}")
    # ---------------- B6-C
    Cf = os.path.join(OUT, "longhorizon30_releases.csv")
    if os.path.exists(Cf):
        C = pd.read_csv(Cf)
        KC = int(C.t.max())
        psC = per_seed(C, KC, ["dataset", "eps_total"])
        smC = summarise(psC, ["dataset", "eps_total"]).assign(kind="summary")
        ctC = contrasts(psC, ["dataset", "eps_total"], "pooled")
        ctC = ctC[ctC.dataset != "pooled"]
        prof = C[C.t >= 1].groupby(["method", "t"]).agg(update_churn=("update_churn", "mean"), update_churn_min=("update_churn", "min"),
                                                        update_churn_max=("update_churn", "max"), lag1=("lag1", "first"),
                                                        pred_disp=("pred_disp", "first"), marg_tv=("marg_tv", "mean"), seeds=("seed", "nunique")).reset_index().assign(kind="profile")
        pd.concat([smC, prof, ctC.assign(kind="contrast")], ignore_index=True).to_csv(os.path.join(OUT, "longhorizon30_summary.csv"), index=False)
        for _, r in smC.iterrows():
            add(f"B6-C K={KC} (bank, eps_total 8)", "mean per-update churn", r.update_churn, r.update_churn_min, r.update_churn_max, r.seeds, r.dataset, r.eps_total, r.method,
                note=f"cum@{KC} {r.cum_churn_K:.3f}; margTV {r.marg_tv:.4f}; TSTR {r.tstr_acc:.4f}; c {r.c:.3f}; eps_m {r.eps_m:.3f}")
        for _, r in ctC[(ctC.kind == "ratio") & (ctC.metric == "update_churn") & ctC.contrast.isin(["STAB-COUPLE / OPT-COUPLE", "STAB-COUPLE / AR-COUPLE", "OPT-COUPLE / OURS-1", "OURS-1 / REGEN"])].iterrows():
            add(f"B6-C K={KC} contrasts", f"{r.contrast} per-update churn", r.value, r.ci90_lo, r.ci90_hi, r.k, r.dataset, r.eps_total, note=r.label)
    # ---------------- B6-D
    Df = os.path.join(OUT, "regimes_releases.csv")
    if os.path.exists(Df):
        D = pd.read_csv(Df)
        D["cohort_err"] = np.abs(D.get("cohort_share_syn", np.nan) - D.get("cohort_share_real", np.nan))
        ps = D[D.t >= 1].groupby(["regime", "seed", "method"]).agg(update_churn=("update_churn", "mean"), marg_tv=("marg_tv", "mean"),
                                                                     cohort_err=("cohort_err", "mean"), cum=("cum_churn", "last")).reset_index()
        orc = ps[ps.method == "ORACLE-COUPLE"].set_index(["regime", "seed"]).update_churn
        ps["oracle_churn"] = ps.set_index(["regime", "seed"]).index.map(orc)
        ps["excess_churn"] = ps.update_churn - ps.oracle_churn
        rows = []
        for (reg, m), q in ps.groupby(["regime", "method"]):
            rows.append(dict(regime=reg, method=m, seeds=q.seed.nunique(), update_churn=q.update_churn.mean(), oracle_churn=q.oracle_churn.mean(),
                             excess_churn=q.excess_churn.mean(), excess_min=q.excess_churn.min(), excess_max=q.excess_churn.max(),
                             marg_tv=q.marg_tv.mean(), cohort_err=q.cohort_err.mean() if reg == "COHORT" else np.nan))
        RD = pd.DataFrame(rows)
        ext = []
        for reg, q in ps.groupby("regime"):
            pv = q.pivot_table(index="seed", columns="method", values=["excess_churn", "marg_tv", "cohort_err"])
            for a in ("OURS-1", "STAB-COUPLE"):
                x = pv["excess_churn"][["REGEN", a]].dropna()
                r, lo, hi, k, lab = ratio_ci(x["REGEN"], x[a])
                ext.append(dict(regime=reg, method=a, contrast=f"excess REGEN / {a}", value=r, ci90_lo=lo, ci90_hi=hi, k=k, label=lab))
                add("B6-D regimes", f"excess churn ratio REGEN / {a}", r, lo, hi, k, "adult", 8, note=f"{reg}; {lab}")
            for m in ("OURS-1", "STAB-COUPLE", "ORACLE-COUPLE"):
                x = pv["marg_tv"][[m, "REGEN"]].dropna()
                mm, lo, hi, k, lab = diff_label(x[m] - x["REGEN"], MARGIN["marg_tv"])
                ext.append(dict(regime=reg, method=m, contrast=f"marg_tv {m} - REGEN", value=mm, ci90_lo=lo, ci90_hi=hi, k=k, label=lab))
                if reg == "COHORT":
                    x = pv["cohort_err"][[m, "REGEN"]].dropna()
                    mm, lo, hi, k, lab = diff_label(x[m] - x["REGEN"], MARGIN["cohort_err"])
                    ext.append(dict(regime=reg, method=m, contrast=f"cohort tracking error {m} - REGEN", value=mm, ci90_lo=lo, ci90_hi=hi, k=k, label=lab))
                    add("B6-D regimes", f"COHORT tracking error {m} - REGEN", mm, lo, hi, k, "adult", 8, note=lab)
        pd.concat([RD.assign(kind="summary"), pd.DataFrame(ext).assign(kind="contrast")], ignore_index=True).to_csv(os.path.join(OUT, "regimes_summary.csv"), index=False)
        for _, r in RD.iterrows():
            add("B6-D regimes", "mean per-update churn / excess over ORACLE", r.update_churn, r.excess_min, r.excess_max, r.seeds, "adult", 8, r.method,
                note=f"{r.regime}: ORACLE {r.oracle_churn:.4f}; excess {r.excess_churn:.4f}; margTV {r.marg_tv:.4f}" +
                     (f"; cohort err {r.cohort_err:.4f}" if r.regime == "COHORT" else "") + " (CI cols = excess range)")
    # ---------------- B6-E
    Ef = os.path.join(OUT, "scale_releases.csv")
    if os.path.exists(Ef):
        E = pd.read_csv(Ef)
        MEM = pd.read_csv(os.path.join(OUT, "scale_memory.csv")) if os.path.exists(os.path.join(OUT, "scale_memory.csv")) else pd.DataFrame()
        DL = pd.read_csv(os.path.join(OUT, "delta_sizes.csv")) if os.path.exists(os.path.join(OUT, "delta_sizes.csv")) else pd.DataFrame()
        SC = ["count_full_sec", "count_incremental_sec", "noise_sec", "fit_sec", "sample_sec", "couple_sec", "metrics_sec"]
        un = E[~E.traced]
        rows = []
        for (sub, n, d), q in E.groupby(["sub", "n", "d"]):
            qu = un[(un["sub"] == sub) & (un.n == n) & (un.d == d)]
            r = dict(sub=sub, n=n, d=d, M=q.M.iloc[0])
            for c in SC:
                v = qu[qu.t >= 1][c] if c in ("count_incremental_sec",) else qu[c]
                if c == "sample_sec":
                    v = qu[(qu.method == "REGEN")][c]
                if c == "couple_sec":
                    v = qu[(qu.method != "REGEN") & (qu.t >= 1)][c]
                r["median_" + c] = float(v.median()) if len(v) else np.nan
            for m in ("REGEN", "OURS-1", "STAB-COUPLE"):
                z = q[(q.method == m) & (q.t >= 1)]
                r[f"churn_{m}"] = z.update_churn.mean()
                r[f"positional_churn_{m}"] = z.positional_churn.mean()
                r[f"marg_tv_{m}"] = q[q.method == m].marg_tv.mean()
                r[f"tstr_{m}"] = q[q.method == m].tstr_acc.mean()
                if m != "REGEN":
                    r[f"proposals_per_row_{m}"] = z.proposals_per_row.mean()
                    r[f"replaced_{m}"] = z.replaced.mean()
                if len(DL):
                    dz = DL[(DL["sub"] == sub) & (DL.n == n) & (DL.d == d) & (DL.method == m)]
                    r[f"delta_full_ratio_{m}"] = dz.ratio.mean() if len(dz) else np.nan
            if len(MEM):
                mz = MEM[(MEM["sub"] == sub) & (MEM.n == n) & (MEM.d == d)]
                for st, g in mz.groupby("stage"):
                    r[f"peak_gb_{st}"] = g.peak_traced_gb.max()
            rows.append(r)
        ES = pd.DataFrame(rows).sort_values(["sub", "d", "n"])
        ES.to_csv(os.path.join(OUT, "scale_summary.csv"), index=False)
        sl = []
        e1 = ES[ES["sub"] == "E-1"]
        e2 = pd.concat([ES[ES["sub"] == "E-2"], e1[e1.n == 250_000]]).sort_values("d")
        for nm, q, x in (("n", e1, "n"), ("d", e2, "d")):
            for c in SC:
                y = q["median_" + c]
                ok = (y > 0) & np.isfinite(y)
                if ok.sum() >= 2:
                    b = np.polyfit(np.log(q[x][ok].astype(float)), np.log(y[ok]), 1)[0]
                    sl.append(dict(against=nm, stage=c, slope=b, points=int(ok.sum())))
                    add("B6-E slopes", f"log-log slope of median {c} vs {nm}", b, k=int(ok.sum()))
        pd.DataFrame(sl).to_csv(os.path.join(OUT, "scale_slopes.csv"), index=False)
        for _, r in ES.iterrows():
            add("B6-E scale", f"{r['sub']} n={r.n} d={r.d}: churn OURS-1 / STAB / REGEN", r["churn_OURS-1"], dataset="acs", method="OURS-1",
                note=f"STAB {r['churn_STAB-COUPLE']:.5f}; REGEN {r['churn_REGEN']:.4f}; fit {r.median_fit_sec:.2f}s; couple {r.median_couple_sec:.2f}s; "
                     f"proposals/row OURS-1 {r['proposals_per_row_OURS-1']:.5f}; delta/full OURS-1 {r.get('delta_full_ratio_OURS-1', np.nan):.5f}; "
                     f"margTV {r['marg_tv_OURS-1']:.4f}; TSTR {r['tstr_OURS-1']:.4f}; M {r.M}")
    # ---------------- integrity
    hb = json.load(open(os.path.join(OUT, "hashes_before.json")))
    ha = hashes_after()
    json.dump(ha, open(os.path.join(OUT, "hashes_after.json"), "w"), indent=1)
    same = {k: hb.get(k) == ha.get(k) for k in hb}
    SM = pd.DataFrame(S)
    SM.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    # ---------------- README (tables; findings are appended separately after reading the results)
    st = meta["state"]
    Rm = ["# dpdel campaign block 6: equal-lifetime-budget noise designs, STAB-Σ, K = 30, deletion regimes, ACS scalability", "",
          "Command `python experiments/run_campaign_b6.py`, report `python experiments/report_b6.py`. Same interpreter, BELOW_NORMAL priority, "
          f"1 thread per process, a spawn process pool of **{st.get('workers')} workers** (= min(4, floor(16 logical cores / 1 thread) − 1)); "
          "Stage E serial. No GPU, no network, no figures. "
          f"Total **{meta['total_min']:.1f} min** (target 120, cap 180).", "",
          "New code: `dpdel/noise_designs.py` (byte-identical copy of `scripts/noise_designs_ref.py`), `dpdel/acs.py`, "
          "`experiments/run_campaign_b6.py`, `experiments/report_b6.py`, and `tests/test_b6.py` (needed for the pytest tests). "
          "No existing module changed; MST-PUB needed no new argument (it already takes S and the σ dict).", "",
          f"**Lifetime conversion:** {meta['conversion']}. Per-release ρ_m = ρ_total / c.", "",
          "## Minutes per stage", "", md(pd.DataFrame([dict(stage=k, minutes=v) for k, v in meta["stage_min"].items()]), 2), "",
          "Forecasts: " + "; ".join(f"{f['when']}: {f['total_min']:.1f} min" for f in meta["forecasts"]), "",
          "Reductions: " + ("; ".join(meta["reductions"]) if meta["reductions"] else "none"), "",
          "## Tests", ""]
    for t in meta["tests"]:
        Rm.append(f"- {t['checkpoint']}: {t['result'].strip()[:400]}")
    Rm += ["", "## Integrity", "", "| group | files | byte-identical before/after |", "|---|---|---|"]
    for k in hb:
        Rm.append(f"| {k} | {len(hb[k])} | **{same[k]}** |")
    Rm += ["", "Full SHA-256 lists: `hashes_before.json`, `hashes_after.json`.", "",
           "## Stage D COHORT value", "", f"`{json.dumps(st.get('cohort'))}`", "",
           "## Held-out 3-way triples (30 per dataset; rng 20261209; no tree edge among a triple's pairs, PI decision)", ""]
    for nm, trs in (st.get("triple_names") or {}).items():
        Rm.append(f"- **{nm}**: " + "; ".join("(" + ", ".join(t) + ")" for t in trs))
    Rm += ["", "## Stage E", "", f"2M: {st.get('E_2M')}. ACS: see acs_meta.json / acs_domain.csv.", "",
           "## B6-A summary (budget-matched, seed means)", "", md(smA[["dataset", "eps_total", "method", "seeds", "c", "eps_m", "update_churn", "cum_churn_K",
                                                                       "marg_tv", "tv3", "tstr_acc", "pfr_lr", "pred_disp"]], 4), "",
           "## summary.csv", "", md(SM, 4), ""]
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(Rm))
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 160)
    print("integrity", same)


if __name__ == "__main__":
    main()
