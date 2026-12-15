"""summary.csv, decision.csv, figures (a)-(d), README for dpdel pilot v1."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
MCOLS = ["churn_aligned", "churn_multiset", "tree_changed", "ms", "pick1", "pick2",
         "marg_tv", "tstr_acc", "eps_pair_replace", "eps_pair_addremove", "n_replaced", "n_removed"]


def morder(ms):
    base = ["NO-UNLEARN", "REGEN", "SUBTRACT"]
    ours = sorted([m for m in ms if m.startswith("OURS")], key=lambda s: float(s.split("-")[1]))
    return [m for m in base if m in ms] + ours


def summarize(runs):
    r = runs.copy()
    r["tree_changed"] = r.tree_changed.astype(float)
    g = r.groupby(["dataset", "eps", "method"])[MCOLS]
    s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    s = s.join(r.groupby(["dataset", "eps", "method"])["tstr_acc"].count().rename("n_util")).reset_index()
    s["n_trials"] = g.size().values
    return s


def best_score(runs):
    """Per method: the score (1 or 2) with the higher mean pick rate over all cells."""
    m = runs.groupby("method")[["pick1", "pick2"]].mean()
    return {k: ("pick1" if v.pick1 >= v.pick2 else "pick2") for k, v in m.iterrows()}


def decide(runs, ex, stream, meta):
    D = []
    dsets = list(dict.fromkeys(runs.dataset))
    bs = best_score(runs)
    cell = runs.groupby(["dataset", "eps", "method"])
    pick = {k: g[bs[k[2]]].mean() for k, g in cell}
    # G1
    det, ok = [], True
    for eps in (1.0, 4.0):
        c = sum(pick[(d, eps, "SUBTRACT")] >= 0.75 for d in dsets)
        ok &= c >= 2
        det.append(f"eps={eps:g}: {c}/3 [" + ", ".join(f"{d} {pick[(d, eps, 'SUBTRACT')]:.3f}" for d in dsets) + "]")
    D.append(dict(gate="G1", rule="SUBTRACT best-score pick >= 0.75 on >= 2/3 datasets at both eps",
                  result="PASS" if ok else "FAIL", value=f"score={bs['SUBTRACT']}", detail="; ".join(det)))
    # G2
    vals = {(d, e): pick[(d, e, "OURS-1")] for d in dsets for e in (1.0, 4.0)}
    ok = all(v <= 0.55 for v in vals.values())
    D.append(dict(gate="G2", rule="OURS lam=1 best-score pick <= 0.55 on every dataset, both eps",
                  result="PASS" if ok else "FAIL", value=f"max {max(vals.values()):.3f} (score={bs['OURS-1']})",
                  detail=", ".join(f"{d} eps{e:g} {v:.3f}" for (d, e), v in vals.items())))
    # G3
    m = cell[["churn_aligned", "churn_multiset"]].mean()
    good, det = 0, []
    for d in dsets:
        c1, c4 = m.loc[(d, 1.0, "OURS-1"), "churn_aligned"], m.loc[(d, 4.0, "OURS-1"), "churn_aligned"]
        r1, r4 = m.loc[(d, 1.0, "REGEN"), "churn_multiset"], m.loc[(d, 4.0, "REGEN"), "churn_multiset"]
        okd = (c4 <= 0.25) and (c1 <= 0.50) and (r1 >= 0.80) and (r4 >= 0.80)
        good += okd
        det.append(f"{d}: OURS-1 aligned eps1 {c1:.3f}/eps4 {c4:.3f}; REGEN multiset eps1 {r1:.3f}/eps4 {r4:.3f}"
                   f" -> {'ok' if okd else 'no'}")
    D.append(dict(gate="G3", rule="OURS-1 churn_aligned <=0.25 (eps4) & <=0.50 (eps1) AND REGEN churn_multiset >=0.80, on >= 2/3 datasets",
                  result="PASS" if good >= 2 else "FAIL", value=f"{good}/3", detail="; ".join(det)))
    # G4
    pmin = min(ex[["chi2_p", "ks_cell_p"]].min())
    ok_ex = pmin > 0.01
    det = [f"lam={r.lam:g}: chi2 p {r.chi2_p:.3f}, KS cell p {r.ks_cell_p:.3f}" for r in ex.itertuples()]
    u = runs[runs.tstr_acc.notna()]
    ok_u, det_u = True, []
    for d in dsets:
        for e in (1.0, 4.0):
            for col in ("tstr_acc", "marg_tv"):
                a = u[(u.dataset == d) & (u.eps == e) & (u.method == "OURS-1")][col]
                b = u[(u.dataset == d) & (u.eps == e) & (u.method == "REGEN")][col]
                se = np.sqrt(a.var() / len(a) + b.var() / len(b))
                diff = a.mean() - b.mean()
                okc = abs(diff) <= 2 * se
                ok_u &= okc
                if not okc or col == "tstr_acc":
                    det_u.append(f"{d} eps{e:g} {col}: OURS-1 {a.mean():.4f} vs REGEN {b.mean():.4f} "
                                 f"(diff {diff:+.4f}, 2SE {2 * se:.4f}){'' if okc else ' FAIL'}")
    D.append(dict(gate="G4a", rule="all Stage 4 chi-square and KS(cell) p > 0.01 (lam 0, 0.25, 1)",
                  result="PASS" if ok_ex else "FAIL", value=f"min p {pmin:.3f}", detail="; ".join(det)))
    D.append(dict(gate="G4b", rule="OURS-1 TSTR acc and marginal TV within 2 SE of REGEN, every dataset (both eps)",
                  result="PASS" if ok_u else "FAIL", value="", detail="; ".join(det_u)))
    D.append(dict(gate="G4", rule="G4a and G4b", result="PASS" if (ok_ex and ok_u) else "FAIL", value="", detail=""))
    g5 = meta["total_min"] <= 40
    D.append(dict(gate="G5", rule="<= 40 min", result="PASS" if g5 else "FAIL",
                  value=f"{meta['total_min']:.2f} min", detail="; ".join(meta["reductions"]) or "no reductions"))
    res = {d["gate"]: d["result"] for d in D}
    D.append(dict(gate="OVERALL", rule="GO iff G1-G4 pass",
                  result="GO" if all(res[g] == "PASS" for g in ("G1", "G2", "G3", "G4")) else "NO-GO",
                  value="", detail=""))
    # non-gated
    cv = cell[["churn_aligned", "eps_pair_replace"]].mean()
    D.append(dict(gate="INFO-curve", rule="churn_aligned vs eps_pair (replace-one), per dataset/eps", result="",
                  value="", detail="; ".join(f"{d} eps{e:g} {mm}: churn {r.churn_aligned:.3f} eps_pair {r.eps_pair_replace:.3g}"
                                             for (d, e, mm), r in cv.iterrows() if mm.startswith("OURS") or mm == "SUBTRACT")))
    tc = cell["tree_changed"].mean()
    D.append(dict(gate="INFO-tree", rule="tree-change rate", result="", value="",
                  detail="; ".join(f"{d} eps{e:g} {mm}: {v:.3f}" for (d, e, mm), v in tc.items() if mm != "NO-UNLEARN")))
    last = stream[stream.step == stream.step.max()]
    D.append(dict(gate="INFO-stage5", rule="adult stream, after 100 deletions", result="", value="",
                  detail="; ".join(f"eps{r.eps:g} {r.method}: ever-changed {r.cum_ever_changed:.3f}, multiset vs S0 {r.cum_multiset_vs_S0:.3f}"
                                   for r in last.itertuples())))
    # seed-cluster SE (non-gated): trials within a seed share one initial release
    det_c = []
    for d in dsets:
        for e in (1.0, 4.0):
            for col in ("tstr_acc", "marg_tv"):
                a = u[(u.dataset == d) & (u.eps == e) & (u.method == "OURS-1")].groupby("seed")[col].mean()
                b = u[(u.dataset == d) & (u.eps == e) & (u.method == "REGEN")].groupby("seed")[col].mean()
                if len(a) > 1:
                    se = np.sqrt(a.var() / len(a) + b.var() / len(b))
                    det_c.append(f"{d} eps{e:g} {col}: diff {a.mean() - b.mean():+.4f}, 2SE_cluster {2 * se:.4f}"
                                 f" {'ok' if abs(a.mean() - b.mean()) <= 2 * se else 'outside'}")
    D.append(dict(gate="INFO-G4b-cluster", rule="G4b with seed-cluster SE (non-gated diagnostic)",
                  result="", value="", detail="; ".join(det_c)))
    ms = cell["ms"].mean()
    D.append(dict(gate="INFO-ms", rule="ms per deletion", result="", value="",
                  detail="; ".join(f"{d} eps{e:g} {mm}: {v:.1f}" for (d, e, mm), v in ms.items()
                                   if mm in ("REGEN", "OURS-1", "OURS-0.1", "SUBTRACT"))))
    return pd.DataFrame(D), bs


def figures(runs, stream, out, bs):
    plt.rcParams.update({"font.size": 8})
    dsets = list(dict.fromkeys(runs.dataset))
    order = morder(set(runs.method))
    cell = runs.groupby(["dataset", "eps", "method"])
    # (a)
    fig, axs = plt.subplots(len(dsets), 2, figsize=(8, 2.6 * len(dsets)), squeeze=False)
    for i, d in enumerate(dsets):
        for j, e in enumerate((1.0, 4.0)):
            ax = axs[i, j]
            g = runs[(runs.dataset == d) & (runs.eps == e)].groupby("method")
            ours = [m for m in order if m.startswith("OURS")]
            xs = [g.get_group(m).eps_pair_replace.mean() for m in ours]
            ys = [g.get_group(m).churn_aligned.mean() for m in ours]
            ax.plot(xs, ys, "o-", color=OI[0], label="OURS-λ")
            for m, x, y in zip(ours, xs, ys):
                ax.annotate(m.split("-")[1], (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
            rg = g.get_group("REGEN")
            ax.plot(rg.eps_pair_replace.mean(), rg.churn_multiset.mean(), "s", color=OI[3], label="REGEN (multiset churn)")
            sb = g.get_group("SUBTRACT")
            xmax = max(xs) * 3
            ax.plot(xmax, sb.churn_aligned.mean(), ">", color=OI[2], ms=8, label="SUBTRACT (ε_pair = ∞)")
            ax.set_xscale("log")
            ax.set_title(f"{d}, ε={e:g}")
            ax.set_xlabel("ε_pair (replace-one, δ=1e-5)")
            ax.set_ylabel("churn")
            if i == 0 and j == 0:
                ax.legend(fontsize=6)
    fig.suptitle("(a) churn vs transcript privacy")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_a_tradeoff.png"), dpi=150)
    plt.close(fig)
    # (b)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for j, e in enumerate((1.0, 4.0)):
        ax = axs[j]
        w = 0.8 / len(order)
        for k, m in enumerate(order):
            v = [cell.get_group((d, e, m))[bs[m]].mean() for d in dsets]
            ax.bar(np.arange(len(dsets)) + (k - len(order) / 2 + .5) * w, v, w, color=OI[k % 8], label=m)
        ax.axhline(0.5, ls="--", color="k", lw=1)
        ax.set_xticks(range(len(dsets)), dsets)
        ax.set_title(f"(b) diff-attack pick rate (best score), ε={e:g}")
        ax.set_ylabel("pick rate (chance 0.5)")
        ax.set_ylim(0, 1.05)
    axs[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_b_attack.png"), dpi=150)
    plt.close(fig)
    # (c)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    om = [m for m in order if m != "NO-UNLEARN"]
    for j, e in enumerate((1.0, 4.0)):
        ax = axs[j]
        w = 0.8 / len(om)
        for k, m in enumerate(om):
            col = "churn_multiset" if m == "REGEN" else "churn_aligned"
            v = [cell.get_group((d, e, m))[col].mean() for d in dsets]
            ax.bar(np.arange(len(dsets)) + (k - len(om) / 2 + .5) * w, v, w, color=OI[(k + 1) % 8],
                   label=m + (" (multiset)" if m == "REGEN" else ""))
        ax.set_xticks(range(len(dsets)), dsets)
        ax.set_title(f"(c) churn per deletion, ε={e:g}")
        ax.set_ylabel("share of rows changed")
    axs[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_c_churn.png"), dpi=150)
    plt.close(fig)
    # (d)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    k = 0
    for (e, m), g in stream.groupby(["eps", "method"]):
        ax.plot(g.step, g.cum_ever_changed, color=OI[k % 8], ls="-" if e == 4 else "--", label=f"{m} ε={e:g}")
        k += 1
    ax.set_xlabel("deletions applied")
    ax.set_ylabel("share of rows ever changed")
    ax.set_title("(d) adult: sequential deletions")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_d_stream.png"), dpi=150)
    plt.close(fig)


def tbl(df, cols):
    return df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}")


def readme(out, summ, dec, ex, meta):
    L = ["# dpdel pilot v1 — low-churn DP deletion from a released DP synthetic table", "",
         f"Command (from the repository root): `{meta['interpreter']} experiments\\run_pilot_v1.py`",
         "(data were downloaded once beforehand with `experiments\\download_data.py`).",
         f"Python {meta['python']}, priority {meta['priority']}, 5 thread vars = 1, single process.", "",
         f"Total **{meta['total_min']:.2f} min**. Minutes per stage: " +
         ", ".join(f"{k} {v:.2f}" for k, v in meta["stage_min"].items()) +
         " (Stages 2 and 3 are computed inside the Stage 1 trial loop on the same trial outputs; "
         "their time is accounted separately).", "",
         "Reductions: " + ("; ".join(meta["reductions"]) or "none"), "",
         "## Data (OpenML, downloaded once)", "",
         "| file | OpenML data_id | name (version) | shape | target | SHA-256 |", "|---|---|---|---|---|---|"]
    for k, v in meta["datasets"].items():
        L.append(f"| {v['file']} | {v['data_id']} | {v['openml_name']} ({v['version']}) | {v['shape']} | {v['target']} | `{v['sha256']}` |")
    L += ["", f"Encoded: " + "; ".join(f"{k}: n={v['n']}, d={v['d']}, sizes={v['sizes']}" for k, v in meta["dims"].items()), "",
          "## Assumptions", "",
          "- **Public metadata (pilot assumption):** bin edges (8 equal-width over each numeric column's [min,max]), "
          "category lists and the >16 -> top-15 + OTHER merge rule are treated as public; they are not privatised.",
          "- Missing values are their own category NA; the target is an ordinary attribute; 20% stratified hold-out "
          "(seed 0) is used only for TSTR.",
          "- Accounting: replace-one, Δ² = 2·#tables per step; ρ_sel = 0.2ρ, ρ_meas = 0.8ρ. Add/remove = half of each ρ term.",
          "- Gates use, per method, the attack score (1 or 2) with the higher mean pick rate over all dataset×ε cells.",
          "- G4b standard errors are trial-level (50 trials × seeds per cell); trials share one initial release per seed.",
          "- Multiset operations use exact mixed-radix row keys (all three datasets fit in 62 bits).",
          "- Stage 4 toy is vectorised over runs; COUPLE's replacement there is drawn from the residual (P'−P)+/TV, which is "
          "the exact law of the rejection loop. A test checks the toy against the scalar synthesiser.", "",
          "## Tests", ""] + [f"- {t['checkpoint']}: {t['result']}" for t in meta["tests"]] + [
          "", "## Stage 4 exactness", "", "```",
          tbl(ex, ["lam", "chi2_p", "ks_cell_p", "ks_replaced_p", "mean_replaced", "mean_N_tv", "tree_change_rate"]),
          "```", "", "## decision.csv", "", "```", tbl(dec, ["gate", "result", "value"]), "```", ""]
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write("\n".join(L))


def main(out):
    runs = pd.read_csv(os.path.join(out, "runs.csv"))
    ex = pd.read_csv(os.path.join(out, "exactness.csv"))
    stream = pd.read_csv(os.path.join(out, "stream.csv"))
    meta = json.load(open(os.path.join(out, "run_meta.json")))
    summ = summarize(runs)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    dec, bs = decide(runs, ex, stream, meta)
    dec.to_csv(os.path.join(out, "decision.csv"), index=False)
    figures(runs, stream, out, bs)
    readme(out, summ, dec, ex, meta)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 400)
    cols = ["dataset", "eps", "method", "churn_aligned_mean", "churn_multiset_mean", "tree_changed_mean",
            "pick1_mean", "pick2_mean", "marg_tv_mean", "tstr_acc_mean", "ms_mean", "eps_pair_replace_mean"]
    summ["_o"] = summ.method.map({m: i for i, m in enumerate(morder(set(summ.method)))})
    print("\n=== SUMMARY (mean over seeds x trials) ===")
    print(tbl(summ.sort_values(["dataset", "eps", "_o"]), cols))
    print("\n=== STAGE 4 exactness ===")
    print(tbl(ex, ["lam", "chi2_p", "ks_cell_p", "ks_replaced_p", "mean_replaced", "mean_N_tv"]))
    print("\n=== decision.csv ===")
    for r in dec.itertuples():
        print(f"{r.gate:12s} {str(r.result):6s} {str(r.value):28s} {r.detail}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "pilot_v1"))
