"""Campaign block 1 report: A1-A5, summary.csv, a1_table.csv, figures, integrity, README.
Usage: python experiments/report_b1.py [OUT]"""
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
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MCOL = {"REGEN": PAL[0], "SUBTRACT": PAL[1], "OURS-1": PAL[2], "OURS-0.5": PAL[3]}
ATT = {"pick_syn1": "A-SYN score 1", "pick_syn2": "A-SYN score 2", "pick_adrop": "A-DROP-P (primary)",
       "pick_adrop_spec": "A-DROP as specified"}
CELLS = [("adult", 1.0), ("adult", 4.0), ("bank-marketing", 1.0), ("bank-marketing", 4.0)]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#666666"})


def seedmeans(df, cond, col):
    d = df
    for k, v in cond.items():
        d = d[d[k] == v]
    return d.groupby("seed")[col].mean()


def ci(x, level=0.90):
    x = np.asarray(x, float)
    k = len(x)
    m = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(k)) if k > 1 else np.nan
    tc = stats.t.ppf(0.5 + level / 2, k - 1) if k > 1 else np.nan
    return m, se, m - tc * se, m + tc * se, k


def tost(diffs, margin):
    m, se, lo, hi, k = ci(diffs)
    return dict(mean_diff=m, se=se, ci90_lo=lo, ci90_hi=hi, df=k - 1, margin=margin,
                equivalent=bool(lo > -margin and hi < margin))


def main(OUT):
    P = pd.read_csv(os.path.join(OUT, "rows_targets.csv"))
    TR = pd.read_csv(os.path.join(OUT, "rows_trials.csv"))
    CE = pd.read_csv(os.path.join(OUT, "census.csv"))
    IT = pd.read_csv(os.path.join(OUT, "iters.csv"))
    SP = pd.read_csv(os.path.join(OUT, "split_check.csv"))
    meta = json.load(open(os.path.join(OUT, "run_meta.json")))
    ntr = int(meta["flags"]["s1_trials"])
    n_ex = int((P.trial >= ntr).sum()), int((TR.trial >= ntr).sum())
    P, TR = P[P.trial < ntr], TR[TR.trial < ntr]  # rows run before the ladder took effect are kept in the CSVs
    summ = []

    def S(section, metric, mean, se=np.nan, k=np.nan, dataset="", eps=np.nan, method="", note=""):
        summ.append(dict(section=section, dataset=dataset, eps=eps, method=method, metric=metric, mean=mean, se=se,
                         k=k, note=note))

    # ---------------- A1
    a1 = []
    for comp in ("OURS-1", "OURS-0.5"):
        for att in ("pick_syn1", "pick_syn2", "pick_adrop", "pick_adrop_spec"):
            for ds, e in CELLS:
                d = (seedmeans(P, dict(dataset=ds, eps=e, method=comp), att)
                     - seedmeans(P, dict(dataset=ds, eps=e, method="REGEN"), att)).dropna()
                m, se, lo, hi, k = ci(d)
                lab = "no material extra leak" if (lo > -0.05 and hi < 0.05) else \
                    ("extra leak" if lo > 0.05 else "inconclusive")
                a1.append(dict(comparison=f"{comp} - REGEN", attack=ATT[att], dataset=ds, eps=e, mean_diff=m, se=se,
                               ci90_lo=lo, ci90_hi=hi, df=k - 1, label=lab, primary=att != "pick_adrop_spec"))
    A1 = pd.DataFrame(a1)
    A1.to_csv(os.path.join(OUT, "a1_table.csv"), index=False)
    cnt = A1[A1.primary].label.value_counts().to_dict()
    cnt_spec = A1[~A1.primary].label.value_counts().to_dict()
    for k_, v in cnt.items():
        S("A1", f"count[{k_}] (24 primary)", v)
    for k_, v in cnt_spec.items():
        S("A1", f"count[{k_}] (8 A-DROP as specified)", v)

    # ---------------- A2 / A3
    a2 = []
    for ds, e in CELLS:
        for meth in ("REGEN", "OURS-1", "OURS-0.5"):
            for att in ATT:
                pm = seedmeans(P, dict(dataset=ds, eps=e, method=meth), att)
                m, se, lo, hi, k = ci(pm)
                cr = P[(P.dataset == ds) & (P.eps == e) & (P.method == meth)].ceil_rigorous.mean()
                cg = P[(P.dataset == ds) & (P.eps == e) & (P.method == meth)].ceil_gauss.mean()
                a2.append(dict(stage=1, dataset=ds, eps=e, method=meth, attack=ATT[att], pick=m, se=se, ci90_lo=lo,
                               ci90_hi=hi, ceil_rigorous=cr, ceil_gauss=cg, sound=bool(m <= cr + 2 * se),
                               above_gauss=bool(m > cg)))
    for e in sorted(CE.eps.unique()):
        for meth in CE.method.unique():
            for att, nm in (("pick_syn1", "A-SYN score 1"), ("pick_syn2", "A-SYN score 2"), ("pick_marg_w", "A-MARG-W")):
                pm = seedmeans(CE, dict(eps=e, method=meth), att)
                m, se, lo, hi, k = ci(pm)
                cr = CE[(CE.eps == e) & (CE.method == meth)].ceil_rigorous.mean()
                cg = CE[(CE.eps == e) & (CE.method == meth)].ceil_gauss.mean()
                a2.append(dict(stage=2, dataset="census-income", eps=e, method=meth, attack=nm, pick=m, se=se,
                               ci90_lo=lo, ci90_hi=hi, ceil_rigorous=cr, ceil_gauss=cg, sound=bool(m <= cr + 2 * se),
                               above_gauss=bool(m > cg)))
    A2 = pd.DataFrame(a2)
    A2.to_csv(os.path.join(OUT, "a2_soundness.csv"), index=False)
    S("A2", "cases sound (pick <= rigorous + 2SE)", int(A2.sound.sum()), k=len(A2))
    S("A2", "cases pick > Gaussian reference", int(A2.above_gauss.sum()), k=len(A2))
    for _, r in A2.iterrows():
        S("A2/A3 picks", r.attack, r.pick, r.se, np.nan, r.dataset, r.eps, r.method,
          f"ceil rig {r.ceil_rigorous:.3f} gauss {r.ceil_gauss:.3f}; 90%CI [{r.ci90_lo:.3f},{r.ci90_hi:.3f}]"
          + ("; ABOVE GAUSS" if r.above_gauss else "") + ("" if r.sound else "; NOT SOUND"))

    # ---------------- Stage 1 trial-level
    for ds, e in CELLS:
        for meth in ("REGEN", "OURS-1", "OURS-0.5"):
            for col in ("churn_multiset", "frac_edges_shared", "n_dropped", "eps_del", "eps_rem", "fit_sec"):
                m, se, lo, hi, k = ci(seedmeans(TR, dict(dataset=ds, eps=e, method=meth), col))
                S("Stage1 trials", col, m, se, k, ds, e, meth)

    # ---------------- A4 census
    a4 = {}
    for e in sorted(CE.eps.unique()):
        r_ = seedmeans(CE, dict(eps=e, method="REGEN"), "churn_multiset")
        o_ = seedmeans(CE, dict(eps=e, method="OURS-1"), "churn_multiset")
        m, se, lo, hi, k = ci(r_ / o_)
        S("A4 census", "churn ratio REGEN/OURS-1 (per-seed)", m, se, k, "census-income", e)
        a4[e] = m
        for meth in CE.method.unique():
            for col in ("churn_multiset", "pick_syn1", "pick_syn2", "pick_marg_w", "tstr_acc", "marg_tv", "fit_sec",
                        "frac_edges_shared"):
                if CE[(CE.eps == e) & (CE.method == meth)][col].notna().any():
                    m, se, lo, hi, k = ci(seedmeans(CE, dict(eps=e, method=meth), col))
                    S("A4 census", col, m, se, k, "census-income", e, meth)
    tr = []
    for e in sorted(CE.eps.unique()):
        for comp in [c for c in ("OURS-1", "OURS-0.5") if c in set(CE.method)]:
            for met, mar in (("tstr_acc", 0.01), ("marg_tv", 0.005)):
                d = (seedmeans(CE, dict(eps=e, method=comp), met) - seedmeans(CE, dict(eps=e, method="REGEN"), met)).dropna()
                tr.append(dict(dataset="census-income", eps=e, comparison=f"{comp} - REGEN", metric=met,
                               gated_in_brief=comp == "OURS-1", **tost(d.values, mar)))
    TT = pd.DataFrame(tr)
    TT.to_csv(os.path.join(OUT, "census_tost.csv"), index=False)
    for _, r in TT.iterrows():
        S("A4 census TOST", f"{r.comparison} {r.metric}", r.mean_diff, r.se, r.df + 1, "census-income", r.eps,
          note=f"90%CI [{r.ci90_lo:+.4f},{r.ci90_hi:+.4f}] margin {r.margin} equivalent={r.equivalent}")

    # ---------------- A5 iterations
    U = IT[IT.kind == "update"]
    lo_it, hi_it = int(meta["flags"]["iters"]), int(meta["flags"]["iters_hi"])
    for e in sorted(U.eps.unique()):
        for meth in ("REGEN", "OURS-1"):
            for col in ("churn_multiset", "tstr_acc", "marg_tv"):
                a = seedmeans(U, dict(eps=e, method=meth, iters=hi_it), col)
                b = seedmeans(U, dict(eps=e, method=meth, iters=lo_it), col)
                m, se, lo, hi, k = ci(a - b)
                S("A5 iters", f"{col} {hi_it}-{lo_it}", m, se, k, "adult", e, meth,
                  f"{lo_it}: {b.mean():.4f}, {hi_it}: {a.mean():.4f}; 90%CI [{lo:+.4f},{hi:+.4f}]")
        rat = {it: seedmeans(U, dict(eps=e, method="REGEN", iters=it), "churn_multiset")
               / seedmeans(U, dict(eps=e, method="OURS-1", iters=it), "churn_multiset") for it in (lo_it, hi_it)}
        m, se, lo, hi, k = ci(rat[hi_it] - rat[lo_it])
        S("A5 iters", f"ratio REGEN/OURS-1 {hi_it}-{lo_it}", m, se, k, "adult", e, "",
          f"{lo_it}: {rat[lo_it].mean():.2f}, {hi_it}: {rat[hi_it].mean():.2f}; 90%CI [{lo:+.3f},{hi:+.3f}]")
        for it in (lo_it, hi_it):
            tv = IT[(IT.kind == "clique_tv") & (IT.eps == e) & (IT.iters == it)].max_clique_tv
            S("A5 iters", f"max clique TV vs {meta['flags']['iters_ref']}-it reference, {it} it", tv.mean(),
              tv.std(ddof=1) / np.sqrt(len(tv)) if len(tv) > 1 else np.nan, len(tv), "adult", e)
    reft = IT[IT.kind == "reference"].fit_sec.mean()
    SM = pd.DataFrame(summ)
    SM.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    # ---------------- figures
    fig, axs = plt.subplots(1, 2, figsize=(12, 6), sharex=True)
    for ax, comp in zip(axs, ("OURS-1 - REGEN", "OURS-0.5 - REGEN")):
        s = A1[A1.comparison == comp].reset_index(drop=True)
        for i, r in s.iterrows():
            col = {"A-SYN score 1": PAL[0], "A-SYN score 2": PAL[1], "A-DROP-P (primary)": PAL[2],
                   "A-DROP as specified": "#9c9c9c"}[r.attack]
            ax.plot([r.ci90_lo, r.ci90_hi], [i, i], color=col, lw=2.5, solid_capstyle="round")
            ax.plot(r.mean_diff, i, "o", color=col, ms=4)
        ax.axvspan(-0.05, 0.05, color="#e6e6e6", zorder=0)
        ax.axvline(0, color="#666666", lw=0.8)
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels([f"{r.attack.split(' (')[0]} | {r.dataset[:5]} e{r.eps:g}" for _, r in s.iterrows()], fontsize=7)
        ax.set_title(f"{comp}: 90% CI of per-seed pick difference")
        ax.set_xlabel("pick-rate difference (grey band = +-0.05)")
    fig.suptitle("(a) A1: rows-only leak of OURS relative to regeneration (10 seeds; grey rows = A-DROP as specified)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_a_a1_intervals.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    A2s = A2[A2.stage == 1]
    for ax, att in zip(axs, ATT.values()):
        s = A2s[A2s.attack == att]
        for meth in ("REGEN", "OURS-1", "OURS-0.5"):
            q = s[s.method == meth]
            ax.errorbar(q.ceil_gauss, q.pick, yerr=2 * q.se, fmt="o", color=MCOL[meth], ms=5, capsize=2, label=meth)
            ax.scatter(q.ceil_rigorous, q.pick, marker="|", s=80, color=MCOL[meth])
        ax.plot([0.5, 0.75], [0.5, 0.75], ls="--", color="#666666", lw=1)
        ax.axhline(0.5, color="#9c9c9c", lw=0.8)
        ax.set_title(att); ax.set_xlabel("ceiling (dot at Gaussian, tick at rigorous)")
    axs[0].set_ylabel("pick rate +- 2 SE"); axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle("(b) Row-attack picks against both ceilings (Stage 1; 20 exchangeable holdout decoys)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_b_picks_vs_ceilings.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    labels, xs = [], 0
    for ds, e in CELLS + [("census-income", 1.0), ("census-income", 4.0)]:
        src = CE if ds == "census-income" else TR
        cond = dict(eps=e) if ds == "census-income" else dict(dataset=ds, eps=e)
        for j, meth in enumerate(("REGEN", "OURS-1", "OURS-0.5")):
            if meth not in set(src[(src.eps == e)].method):
                continue
            m, se, _, _, _ = ci(seedmeans(src, dict(cond, method=meth), "churn_multiset"))
            ax.bar(xs + j * 0.27, m, 0.25, yerr=2 * se, color=MCOL[meth], label=meth if xs == 0 else None)
        labels.append((xs + 0.27, f"{ds[:6]}\ne{e:g}" + ("\n(k=10)" if ds != "census-income" else "\n(k=1)")))
        xs += 1
    ax.set_xticks([l[0] for l in labels]); ax.set_xticklabels([l[1] for l in labels], fontsize=8)
    ax.set_ylabel("churn (multiset)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("(c) Churn on real MST: census-income (single deletions) next to adult/bank (batches of 10)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_c_census_churn.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, col in zip(axs, ("churn_multiset", "tstr_acc", "marg_tv")):
        for i, e in enumerate(sorted(U.eps.unique())):
            for j, meth in enumerate(("REGEN", "OURS-1")):
                ys = [seedmeans(U, dict(eps=e, method=meth, iters=it), col).mean() for it in (lo_it, hi_it)]
                ax.plot([lo_it, hi_it], ys, "o-", color=MCOL[meth], ls="-" if e == 4.0 else "--", lw=2,
                        label=f"{meth} eps={e:g}")
        ax.set_xscale("log"); ax.set_xticks([lo_it, hi_it]); ax.set_xticklabels([lo_it, hi_it]); ax.set_title(col)
        ax.set_xlabel("mirror-descent iterations")
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle("(d) Iterations ablation on adult (3 seeds x 3 trials)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_d_iterations.png"), dpi=150); plt.close(fig)

    # ---------------- integrity
    after = os.path.join(OUT, "hashes_after.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "b1_hashes.py"), after], check=True, capture_output=True)
    hb, ha = json.load(open(os.path.join(OUT, "hashes_before.json"))), json.load(open(after))
    same = {k: hb[k] == ha[k] for k in ("pilot_v1", "pilot_v2", "pilot_v3", "code", "data")}
    same["third_party"] = hb["third_party"] == ha["third_party"]
    v3h = json.load(open(os.path.join(ROOT, "results", "pilot_v3", "hashes_after.json")))
    v3t = json.load(open(os.path.join(ROOT, "results", "pilot_v3", "third_party_hashes.json")))
    tp = {k.replace("third_party/private-pgm/", ""): h for k, h in ha["third_party"].items()}
    vs_v3 = dict(data=all(ha["data"].get(f) == h for f, h in v3h["data"].items()),
                 third_party=all(tp.get(f) == h for f, h in v3t["files"].items()))
    head = subprocess.run(["git", "-C", os.path.join(ROOT, "third_party", "private-pgm"), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    ncache = len(os.listdir(os.path.join(OUT, "cache")))
    csize = sum(os.path.getsize(os.path.join(OUT, "cache", f)) for f in os.listdir(os.path.join(OUT, "cache"))) / 2 ** 20

    # ---------------- README
    def md(df, fl=3):
        d = df.copy()
        for c in d.columns:
            if d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{fl}f}")
        return "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n" + \
            "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values)
    sp = SP.groupby("dataset").chi2_p.agg(["min", "count"]).reset_index()
    sp["n_below_0.001"] = SP.groupby("dataset").chi2_p.apply(lambda s: int((s < 0.001).sum())).values
    L = ["# dpdel campaign block 1 — rows-only leak, census on real MST, iterations ablation", "",
         f"Command `python experiments/run_campaign_b1.py`, report `python experiments/report_b1.py`. Interpreter "
         f"{meta['interpreter']} (Python {meta['python']}), priority {meta['priority']}, threads 1, no multiprocessing, "
         f"no GPU, no network. Total **{meta['total_min']:.2f} min** (target 75, cap 90). No go/no-go gates in this block.", "",
         "## Minutes per stage", "", md(pd.DataFrame([dict(stage=k, minutes=v) for k, v in meta["stage_min"].items()]), 2), "",
         "Reductions: " + ("; ".join(meta["reductions"]) if meta["reductions"] else "none"), "",
         f"Stage 1 analysis uses trials < {ntr} for every seed; {n_ex[1]} trial rows ({n_ex[0]} target rows) run "
         "before the reductions took effect (adult eps=1 seed 0, trials 6-7) stay in the CSVs but are excluded.", "",
         "Tests: " + "; ".join(f"{t['checkpoint']}: {t['result'].strip()}" for t in meta["tests"]), "",
         "## Integrity", "",
         f"- results/pilot_v1, pilot_v2, pilot_v3 byte-identical before/after: **{same['pilot_v1']} / {same['pilot_v2']} / "
         f"{same['pilot_v3']}** ({len(hb['pilot_v1'])}, {len(hb['pilot_v2'])}, {len(hb['pilot_v3'])} files)",
         f"- v1–v3 code ({len(hb['code'])} files) unchanged: **{same['code']}**; data unchanged: **{same['data']}**; "
         f"vendored Private-PGM unchanged: **{same['third_party']}** (HEAD {head})",
         f"- re-verified against the v3 record: data {vs_v3['data']}, Private-PGM files {vs_v3['third_party']}",
         "- full lists: `hashes_before.json`, `hashes_after.json`", "", "| file | sha256 (before = after) |", "|---|---|"]
    for grp in ("pilot_v1", "pilot_v2", "pilot_v3", "data"):
        for f, h in hb[grp].items():
            L.append(f"| {f} | {h}{'' if ha[grp].get(f) == h else ' **CHANGED**'} |")
    L += ["", "## Split check", "",
          "Each dataset's train/holdout split is one seeded random split of one table (sklearn train_test_split, "
          "test_size 0.2, random_state 0, stratified on the target — the target is therefore balanced by construction). "
          "Chi-square of train vs holdout counts per attribute (`split_check.csv`):", "", md(sp, 4), "",
          "No attribute has p < 0.001, so Stage 1 proceeded.", "",
          "## Deviations", "",
          "- **A-DROP**: the specified formula (+0.5 smoothing) failed pre-registered test 3. SUBTRACT's pick rate was "
          "0.70 at n=5k and 0.76–0.80 on full adult (bar ≥ 0.9). With a tiny dropped set, every candidate absent from "
          "it gets the same smoothed numerator, so −log p_old dominates and rare candidates win. With the PI's approval, "
          "both are computed. The **primary** A-DROP-P is prior-smoothed: "
          "Σ_t log((n_drop + κ·p_old)/((|drop| + κ)·p_old)), κ = 1, p_old = (n_old + 0.5)/(N + 0.5|cells|). It passes "
          "test 3 (SUBTRACT 0.965, REGEN 0.490 on full adult). The specified A-DROP is reported in full beside it.",
          "- **A-MARG-W on census** uses the 20 exchangeable holdout decoys (v3 used 5 minimum-overlap decoys).",
          "- **Dropped rows**: for OURS, the old rows at the positions the coupling replaced; for REGEN, the multiset "
          "difference old − new. A-SYN keeps the v1–v3 code (its R is the net multiset difference).",
          "- **Ceilings** use the deleted person's realised transcript ρ (selection included), replace-one convention as "
          "in v3; rigorous 1/2 + √(ρ/8) is capped at 1.",
          "- **pytest** runs at the start and the end of the run (not after each stage) to save compute.",
          f"- **Cache**: {ncache} releases in `cache/` ({csize:.0f} MB; gzip pickles of measurements, noise, fitted "
          "junction-tree tables, sampling seeds and generator states, parent release, deleted and decoy indices, and "
          "the rows' SHA-256). Rows are not stored; `b1.Cache.regenerate(rid)` rebuilds them exactly (tests 1 and smoke).",
          f"- Census real MST: same preprocessing as v3; training n = {meta['census']['n']}, d = {meta['census']['d']}, "
          f"dropped {meta['census']['dropped']}. All fits use {meta['flags']['iters']} MD iterations, cold start "
          f"(Stage 3: {meta['flags']['iters']} vs {meta['flags']['iters_hi']}, reference {meta['flags']['iters_ref']}; "
          f"mean reference fit {reft:.0f} s).", "",
          "## A1 — rows-only leak relative to regeneration (per-seed differences, 90% CI, t df 9)", "",
          f"Primary 24: {cnt}. A-DROP as specified (8 extra): {cnt_spec}.", "",
          md(A1[["comparison", "attack", "dataset", "eps", "mean_diff", "ci90_lo", "ci90_hi", "label"]]), "",
          "## A2/A3 — picks against ceilings (seed-clustered; Stage 1 and census)", "",
          md(A2[["stage", "dataset", "eps", "method", "attack", "pick", "se", "ceil_rigorous", "ceil_gauss", "sound",
                 "above_gauss"]]), "",
          "## A4 — census-income on real MST", "", md(SM[SM.section.str.startswith("A4")].drop(columns=["section"]), 4), "",
          "## A5 — iterations", "", md(SM[SM.section == "A5 iters"].drop(columns=["section"]), 4), "",
          "## Stage 1 per-trial summary", "", md(SM[SM.section == "Stage1 trials"].drop(columns=["section", "note"]), 4), ""]
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(L))

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 120)
    pd.set_option("display.max_rows", 500)
    print("=== summary.csv ===")
    print(SM.round(4).to_string(index=False))
    print("\n=== a1_table.csv ===")
    print(A1.round(4).to_string(index=False))
    print("\nintegrity", same, "vs v3", vs_v3)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "campaign_b1"))
