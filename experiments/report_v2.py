"""Pilot v2 report: seed-clustered stats, H1-H6, figures (a)-(e), README, v1 integrity."""
import glob
import hashlib
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]
MORDER = ["REGEN", "SUBTRACT", "OURS-0.1", "OURS-1", "SPLIT", "OURS-1@sel0.4"]
METRICS = ["churn_multiset", "churn_aligned", "tree_changed", "pick_syn1", "pick_syn2", "pick_marg",
           "pick_syn_best", "eps_pair_replace", "eps_pair_addremove", "marg_tv", "tstr_acc", "ms"]


def h(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def clustered(df, keys, col):
    """Per-seed means, then mean and std/sqrt(#seeds)."""
    ps = df.groupby(keys + ["seed"])[col].mean().reset_index()
    g = ps.groupby(keys)[col]
    out = g.mean().to_frame("mean")
    out["se"] = g.std(ddof=1) / np.sqrt(g.count())
    out["n_seeds"] = g.count()
    return out


def diff_clustered(df, sel, a, b, col):
    """Per-seed (mean_a - mean_b), averaged; 2SE clustered."""
    s = df[sel]
    ma = s[s.method == a].groupby("seed")[col].mean()
    mb = s[s.method == b].groupby("seed")[col].mean()
    d = (ma - mb).dropna()
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def add_best(runs):
    m = runs.groupby("method")[["pick_syn1", "pick_syn2"]].mean()
    best = {k: ("pick_syn1" if v.pick_syn1 >= v.pick_syn2 else "pick_syn2") for k, v in m.iterrows()}
    runs["pick_syn_best"] = [r[best[r.method]] for _, r in runs[["method", "pick_syn1", "pick_syn2"]].assign(
        **{}).iterrows()] if False else np.where(runs.method.map(best) == "pick_syn1", runs.pick_syn1, runs.pick_syn2)
    return best


def summarize(runs):
    r = runs.copy()
    r["tree_changed"] = r.tree_changed.astype(float)
    parts = []
    for col in METRICS:
        c = clustered(r[r[col].notna()], ["dataset", "eps", "method"], col)
        c.columns = [f"{col}_mean", f"{col}_se", f"{col}_nseeds"]
        parts.append(c)
    return pd.concat(parts, axis=1).reset_index()


def decide(runs, batch, stream, regime, ex, meta, best):
    D = []
    S = summarize(runs).set_index(["dataset", "eps", "method"])
    AB = ["adult", "bank-marketing"]
    ALL = list(dict.fromkeys(runs.dataset))
    E = [1.0, 4.0]
    # H1
    ok, det = True, []
    for d in AB:
        for e in E:
            ps, pm = S.loc[(d, e, "SUBTRACT"), "pick_syn_best_mean"], S.loc[(d, e, "SUBTRACT"), "pick_marg_mean"]
            okc = ps >= 0.75 and pm >= 0.95
            ok &= okc
            det.append(f"{d} eps{e:g}: A-SYN {ps:.3f}, A-MARG {pm:.3f}{'' if okc else ' FAIL'}")
    D.append(dict(gate="H1", rule="adult+bank, both eps: SUBTRACT A-SYN >= 0.75 and A-MARG >= 0.95",
                  result="PASS" if ok else "FAIL", value=f"A-SYN score={best['SUBTRACT']}", detail="; ".join(det)))
    # H2
    ok, det = True, []
    for d in ALL:
        for e in E:
            ps = S.loc[(d, e, "OURS-1"), "pick_syn_best_mean"]
            dm, se = diff_clustered(runs, (runs.dataset == d) & (runs.eps == e), "OURS-1", "REGEN", "pick_marg")
            okc = ps <= 0.55 and abs(dm) <= 0.03
            ok &= okc
            det.append(f"{d} eps{e:g}: A-SYN {ps:.3f}; A-MARG OURS-1 {S.loc[(d, e, 'OURS-1'), 'pick_marg_mean']:.3f} "
                       f"vs REGEN {S.loc[(d, e, 'REGEN'), 'pick_marg_mean']:.3f} (diff {dm:+.3f}, 2SE {2 * se:.3f})"
                       f"{'' if okc else ' FAIL'}")
    D.append(dict(gate="H2", rule="every dataset, both eps: OURS-1 A-SYN <= 0.55 and |A-MARG(OURS-1) - A-MARG(REGEN)| <= 0.03 (seed-clustered mean diff)",
                  result="PASS" if ok else "FAIL", value=f"A-SYN score={best['OURS-1']}", detail="; ".join(det)))
    # H3
    ok, det = True, []
    for d in AB:
        for e in E:
            o, g = S.loc[(d, e, "OURS-1"), "churn_multiset_mean"], S.loc[(d, e, "REGEN"), "churn_multiset_mean"]
            cap = 0.30 if e == 1 else 0.15
            okc = o <= 0.4 * g and o <= cap
            ok &= okc
            det.append(f"{d} eps{e:g}: OURS-1 {o:.3f} vs 0.4*REGEN {0.4 * g:.3f} (REGEN {g:.3f}), cap {cap}"
                       f"{'' if okc else ' FAIL'}")
    D.append(dict(gate="H3", rule="adult+bank, both eps: OURS-1 churn_multiset <= 0.4*REGEN and <= 0.30 (eps1) / 0.15 (eps4)",
                  result="PASS" if ok else "FAIL", value="", detail="; ".join(det)))
    # H4
    ok, det = True, []
    b1 = batch[batch.method == "OURS-1"]
    cb = clustered(b1, ["dataset", "eps", "k"], "churn_multiset")["mean"]
    for d in AB:
        for e in E:
            c1, c100 = cb[(d, e, 1)], cb.get((d, e, 100), np.nan)
            okc = c100 <= c1 + 0.03
            ok &= okc
            det.append(f"{d} eps{e:g}: k=100 {c100:.3f} vs k=1 {c1:.3f}+0.03{'' if okc else ' FAIL'}")
    fin = stream.sort_values("update").groupby(["eps", "strategy"]).last()["cum_churn_vs_original"]
    for e in E:
        si = fin[(e, "(i) 100 singles OURS-1")]
        siii = fin[(e, "(iii) 1 batch of 100 OURS-1")]
        okc = siii <= 0.5 * si
        ok &= okc
        det.append(f"stream eps{e:g}: (iii) {siii:.3f} vs 0.5*(i) {0.5 * si:.3f} [(i) {si:.3f}]{'' if okc else ' FAIL'}")
    D.append(dict(gate="H4", rule="adult+bank both eps: churn(k=100) <= churn(k=1)+0.03; stream (iii) <= 0.5*(i) at both eps",
                  result="PASS" if ok else "FAIL", value="", detail="; ".join(det)))
    # H5
    pmin = float(ex[["chi2_p", "ks_cell_p"]].min().min())
    ok_ex = pmin > 0.01
    ok_u, det = True, []
    for d in ALL:
        for e in E:
            for m in ("OURS-1", "SPLIT"):
                for col in ("tstr_acc", "marg_tv"):
                    sel = (runs.dataset == d) & (runs.eps == e) & runs[col].notna()
                    dm, se = diff_clustered(runs, sel, m, "REGEN", col)
                    okc = abs(dm) <= 2 * se
                    ok_u &= okc
                    det.append(f"{d} eps{e:g} {m} {col}: diff {dm:+.4f} (2SE {2 * se:.4f}){'' if okc else ' FAIL'}")
    D.append(dict(gate="H5a", rule="every Stage 5 chi2 and KS p > 0.01", result="PASS" if ok_ex else "FAIL",
                  value=f"min p {pmin:.3f}", detail="; ".join(f"{r.config}: chi2 p {r.chi2_p:.3f}, KS p {r.ks_cell_p:.3f}"
                                                            for r in ex.itertuples())))
    D.append(dict(gate="H5b", rule="OURS-1 and SPLIT TSTR acc and marginal TV within 2 seed-clustered SE of REGEN, every dataset/eps",
                  result="PASS" if ok_u else "FAIL", value=f"{sum('FAIL' in x for x in det)} of {len(det)} outside",
                  detail="; ".join(det)))
    D.append(dict(gate="H5", rule="H5a and H5b", result="PASS" if ok_ex and ok_u else "FAIL", value="", detail=""))
    D.append(dict(gate="H6", rule="<= 45 min", result="PASS" if meta["total_min"] <= 45 else "FAIL",
                  value=f"{meta['total_min']:.2f} min", detail="; ".join(meta["reductions"]) or "no reductions"))
    res = {x["gate"]: x["result"] for x in D}
    D.append(dict(gate="OVERALL", rule="GO iff H1-H5 pass",
                  result="GO" if all(res[g] == "PASS" for g in ("H1", "H2", "H3", "H4", "H5")) else "NO-GO",
                  value="", detail=""))
    # non-gated
    det = []
    for d in ALL:
        for e in E:
            det.append(f"{d} eps{e:g}: " + ", ".join(
                f"{m} churn {S.loc[(d, e, m), 'churn_multiset_mean']:.3f} eps_pair {S.loc[(d, e, m), 'eps_pair_replace_mean']:.3g}"
                for m in ("OURS-0.1", "OURS-1", "SPLIT")))
    D.append(dict(gate="INFO-SPLIT", rule="SPLIT vs OURS-1 / OURS-0.1 (churn_multiset, eps_pair replace-one)",
                  result="", value="", detail="; ".join(det)))
    if "OURS-1@sel0.4" in set(runs.method):
        det = [f"{d} eps{e:g}: tree change {S.loc[(d, e, 'OURS-1'), 'tree_changed_mean']:.3f} -> "
               f"{S.loc[(d, e, 'OURS-1@sel0.4'), 'tree_changed_mean']:.3f}; churn {S.loc[(d, e, 'OURS-1'), 'churn_multiset_mean']:.3f} -> "
               f"{S.loc[(d, e, 'OURS-1@sel0.4'), 'churn_multiset_mean']:.3f}; tstr n/a" for d in ALL for e in E]
        D.append(dict(gate="INFO-sel0.4", rule="0.2/0.8 -> 0.4/0.6 budget split, OURS-1", result="", value="",
                      detail="; ".join(det)))
    rr = regime_ratio(regime)
    det = []
    for e in E:
        sub = rr[rr.eps == e].sort_values("n")
        ok_n = sub[sub.ratio >= 2.5].n.min()
        det.append(f"eps{e:g}: " + ", ".join(f"n={int(r.n)} ratio {r.ratio:.2f} (OURS {r.ours:.3f}, REGEN {r.regen:.3f})"
                                              for r in sub.itertuples()) +
                   f"; smallest n with ratio>=2.5: {int(ok_n) if ok_n == ok_n else 'none'}")
    D.append(dict(gate="INFO-regime", rule="REGEN/OURS-1 churn ratio vs n (adult)", result="", value="", detail="; ".join(det)))
    det = [f"eps{e:g} {m}: churn {S.loc[('mushroom', e, m), 'churn_multiset_mean']:.3f}, A-SYN "
           f"{S.loc[('mushroom', e, m), 'pick_syn_best_mean']:.3f}, A-MARG {S.loc[('mushroom', e, m), 'pick_marg_mean']:.3f}"
           for e in E for m in MORDER if ("mushroom", e, m) in S.index]
    D.append(dict(gate="INFO-mushroom", rule="mushroom, separately", result="", value="", detail="; ".join(det)))
    return pd.DataFrame(D), S


def regime_ratio(regime):
    ps = regime.groupby(["eps", "n", "seed", "method"]).churn_multiset.mean().unstack("method")
    ps["r"] = ps["REGEN"] / ps["OURS-1"]
    g = ps.groupby(["eps", "n"])
    out = pd.DataFrame(dict(regen=g["REGEN"].mean(), ours=g["OURS-1"].mean(),
                            ratio_se=g["r"].std(ddof=1) / np.sqrt(g["r"].count()))).reset_index()
    out["ratio"] = out.regen / out.ours
    return out


def figures(runs, batch, stream, regime, S, out):
    plt.rcParams.update({"font.size": 8})
    ALL = list(dict.fromkeys(runs.dataset))
    # (a)
    fig, axs = plt.subplots(len(ALL), 2, figsize=(8.5, 2.6 * len(ALL)), squeeze=False)
    for i, d in enumerate(ALL):
        for j, e in enumerate((1.0, 4.0)):
            ax = axs[i, j]
            fin = [S.loc[(d, e, m), "eps_pair_replace_mean"] for m in MORDER if (d, e, m) in S.index
                   and np.isfinite(S.loc[(d, e, m), "eps_pair_replace_mean"])]
            xinf = max(fin) * 3
            for k, m in enumerate(MORDER):
                if (d, e, m) not in S.index:
                    continue
                x = S.loc[(d, e, m), "eps_pair_replace_mean"]
                y = S.loc[(d, e, m), "churn_multiset_mean"]
                ax.errorbar(xinf if not np.isfinite(x) else x, y, yerr=2 * S.loc[(d, e, m), "churn_multiset_se"],
                            fmt=">" if not np.isfinite(x) else "o", color=OI[k], label=m + (" (ε_pair=∞)" if not np.isfinite(x) else ""))
            ax.set_xscale("log")
            ax.set_title(f"{d}, ε={e:g}")
            ax.set_xlabel("ε_pair (replace-one)")
            ax.set_ylabel("churn_multiset")
            if i == 0 and j == 0:
                ax.legend(fontsize=6)
    fig.suptitle("(a) churn vs transcript privacy (±2 seed-clustered SE)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_a_tradeoff.png"), dpi=150)
    plt.close(fig)
    # (b)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    k = 0
    for (d, e, m), g in batch.groupby(["dataset", "eps", "method"]):
        c = clustered(g, ["k"], "churn_multiset")
        ax.errorbar(c.index, c["mean"], yerr=2 * c["se"], marker="o", color=OI[k % 7],
                    ls="-" if m == "OURS-1" else "--", label=f"{d} ε={e:g} {m}")
        k += 1
    ax.set_xscale("log")
    ax.set_xlabel("batch size k (records deleted in one update)")
    ax.set_ylabel("churn_multiset")
    ax.set_title("(b) churn vs batch size")
    ax.legend(fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_b_batch.png"), dpi=150)
    plt.close(fig)
    # (c)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for j, e in enumerate((1.0, 4.0)):
        for k, (s, g) in enumerate(stream[stream.eps == e].groupby("strategy")):
            g = g.sort_values("update")
            axs[j].plot(np.r_[0, g.requests_done], np.r_[0, g.cum_churn_vs_original], marker="o" if len(g) < 20 else None,
                        color=OI[k], label=s)
        axs[j].set_title(f"(c) adult stream, ε={e:g}")
        axs[j].set_xlabel("deletion requests handled")
        axs[j].set_ylabel("multiset churn vs original release")
    axs[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_c_stream.png"), dpi=150)
    plt.close(fig)
    # (d)
    rr = regime_ratio(regime)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for k, e in enumerate((1.0, 4.0)):
        s = rr[rr.eps == e].sort_values("n")
        ax.errorbar(s.n, s.ratio, yerr=2 * s.ratio_se, marker="o", color=OI[k], label=f"ε={e:g}")
    ax.axhline(2.5, ls="--", color="k", lw=1, label="ratio 2.5")
    ax.set_xscale("log")
    ax.set_xlabel("training size n (adult subsample)")
    ax.set_ylabel("churn ratio REGEN / OURS-1")
    ax.set_title("(d) regime map")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_d_regime.png"), dpi=150)
    plt.close(fig)
    # (e)
    fig, axs = plt.subplots(2, 2, figsize=(10, 6), sharey=True)
    for j, e in enumerate((1.0, 4.0)):
        for i, (col, nm) in enumerate((("pick_syn_best", "A-SYN"), ("pick_marg", "A-MARG"))):
            ax = axs[i, j]
            ms = [m for m in MORDER if any((d, e, m) in S.index for d in ALL)]
            w = 0.8 / len(ms)
            for k, m in enumerate(ms):
                v = [S.loc[(d, e, m), f"{col}_mean"] for d in ALL]
                se = [S.loc[(d, e, m), f"{col}_se"] for d in ALL]
                ax.bar(np.arange(len(ALL)) + (k - len(ms) / 2 + .5) * w, v, w, yerr=np.multiply(se, 2),
                       color=OI[k], label=m, capsize=1)
            ax.axhline(0.5, ls="--", color="k", lw=1)
            ax.set_xticks(range(len(ALL)), ALL)
            ax.set_ylim(0, 1.05)
            ax.set_title(f"(e) {nm} pick rate, ε={e:g}")
            ax.set_ylabel("pick rate (chance 0.5)")
    axs[0, 1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_e_attacks.png"), dpi=150)
    plt.close(fig)


def integrity(out):
    before = json.load(open(os.path.join(out, "v1_hashes_before.json")))
    after_res = {os.path.basename(p): h(p) for p in sorted(glob.glob(os.path.join(ROOT, "results", "pilot_v1", "*")))}
    after_code = {k: h(os.path.join(ROOT, k)) for k in before["v1_code"]}
    json.dump(dict(v1_results=after_res, v1_code=after_code), open(os.path.join(out, "v1_hashes_after.json"), "w"), indent=2)
    return before, after_res, after_code


def tbl(df, cols):
    return df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}")


def readme(out, dec, ex, meta, before, after_res, after_code):
    same_res = before["v1_results"] == after_res
    same_code = before["v1_code"] == after_code
    L = ["# dpdel pilot v2 — confirmatory run with corrected, pre-registered criteria", "",
         f"Command (from the repository root): `{meta['interpreter']} experiments\\run_pilot_v2.py`",
         f"Python {meta['python']}, priority {meta['priority']}, thread vars = 1, single process, no network.", "",
         f"Total **{meta['total_min']:.2f} min**. Minutes per stage: " +
         ", ".join(f"{k} {v:.2f}" for k, v in meta["stage_min"].items()), "",
         "Reductions: " + ("; ".join(meta["reductions"]) or "none"), "",
         "## Data hashes (re-verified, match the v1 README)", ""]
    for k, v in meta["datasets"].items():
        L.append(f"- {v['file']} (OpenML {v['data_id']} '{v['openml_name']}'): `{v['sha256']}`")
    L += ["", f"## v1 integrity: results/pilot_v1 byte-identical = **{same_res}**; v1 code unchanged = **{same_code}**", "",
          "| results/pilot_v1 file | SHA-256 before | SHA-256 after |", "|---|---|---|"]
    for f, hb in before["v1_results"].items():
        L.append(f"| {f} | `{hb}` | `{after_res.get(f, 'MISSING')}` |")
    L += ["", "v1 code files (17) hashed before/after: see `v1_hashes_before.json` / `v1_hashes_after.json`.", "",
          "## Conventions", "",
          "- Statistics: per (dataset, ε, method) per-seed means over trials, then mean and std/√5 (seed-clustered). "
          "Method differences are per-seed differences, averaged, with the same clustering.",
          "- A-SYN gates use, per method, the score (1 or 2) with the higher overall mean pick rate.",
          "- A-MARG uses the brief's unweighted score ⟨R, c(c)⟩ − ‖c(c)‖²/2 over all old tables (selection + measurement); "
          "SPLIT uses λ_sel for selection tables and λ_meas for measurement tables; REGEN λ = 1; SUBTRACT λ = 0.",
          "- H2's 0.03 tolerance is applied to the seed-clustered mean difference; its 2SE is reported.",
          "- Stage 2 batches are nested (B_k = first k of one random 1000-permutation; x = its first member); decoys exclude B.",
          "- Stage 5 reuses the v1 toy harness (`dpdel/toy.py`, unchanged) through `dpdel/toy_v2.py`.", "",
          "## Tests", ""] + [f"- {t['checkpoint']}: {t['result']}" for t in meta["tests"]] + [
          "", "## Stage 5 exactness", "", "```",
          tbl(ex, ["config", "chi2_p", "ks_cell_p", "mean_replaced", "mean_N_tv", "tree_change_rate"]), "```", "",
          "## decision.csv", "", "```", tbl(dec, ["gate", "result", "value"]), "```", ""]
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write("\n".join(L))


def main(out):
    runs = pd.read_csv(os.path.join(out, "runs.csv"))
    batch = pd.read_csv(os.path.join(out, "batch.csv"))
    stream = pd.read_csv(os.path.join(out, "stream.csv"))
    regime = pd.read_csv(os.path.join(out, "regime.csv"))
    ex = pd.read_csv(os.path.join(out, "exactness.csv"))
    meta = json.load(open(os.path.join(out, "run_meta.json")))
    best = add_best(runs)
    dec, S = decide(runs, batch, stream, regime, ex, meta, best)
    summ = S.reset_index()
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    dec.to_csv(os.path.join(out, "decision.csv"), index=False)
    figures(runs, batch, stream, regime, S, out)
    before, after_res, after_code = integrity(out) if os.path.exists(os.path.join(out, "v1_hashes_before.json")) else ({}, {}, {})
    if before:
        readme(out, dec, ex, meta, before, after_res, after_code)
        print(f"v1 results byte-identical: {before['v1_results'] == after_res}; v1 code unchanged: {before['v1_code'] == after_code}")
    pd.set_option("display.width", 250)
    summ["_o"] = summ.method.map({m: i for i, m in enumerate(MORDER)})
    cols = ["dataset", "eps", "method", "churn_multiset_mean", "churn_multiset_se", "tree_changed_mean",
            "pick_syn_best_mean", "pick_marg_mean", "pick_marg_se", "eps_pair_replace_mean", "tstr_acc_mean", "marg_tv_mean", "ms_mean"]
    print("\n=== STAGE 1 SUMMARY (seed-clustered) ===")
    print(tbl(summ.sort_values(["dataset", "eps", "_o"]), cols))
    cb = clustered(batch, ["dataset", "eps", "method", "k"], "churn_multiset").reset_index()
    pb = batch.groupby(["dataset", "eps", "method", "k"])[["pick_syn1", "pick_syn2", "pick_marg"]].mean().reset_index()
    print("\n=== STAGE 2 BATCH ===")
    print(tbl(cb.merge(pb), ["dataset", "eps", "method", "k", "mean", "se", "pick_syn1", "pick_syn2", "pick_marg"]))
    fin = stream.sort_values("update").groupby(["eps", "strategy"]).agg(
        updates=("update", "max"), cum_churn=("cum_churn_vs_original", "last"),
        mean_update_churn=("update_churn_multiset", "mean")).reset_index()
    print("\n=== STAGE 3 STREAM (adult) ===")
    print(tbl(fin, ["eps", "strategy", "updates", "cum_churn", "mean_update_churn"]))
    print("\n=== STAGE 4 REGIME (adult) ===")
    print(tbl(regime_ratio(regime), ["eps", "n", "regen", "ours", "ratio", "ratio_se"]))
    print("\n=== STAGE 5 EXACTNESS ===")
    print(tbl(ex, ["config", "chi2_p", "ks_cell_p", "mean_replaced", "mean_N_tv"]))
    print("\n=== decision.csv ===")
    for r in dec.itertuples():
        print(f"{r.gate:14s} {str(r.result):6s} {str(r.value):26s} {r.detail}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "pilot_v2"))
