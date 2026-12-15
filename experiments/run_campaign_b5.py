"""dpdel campaign block 5 -- python experiments/run_campaign_b5.py (outputs -> results/campaign_b5). No figures.
Order: (hashes, audit done before) -> opt_sigma table -> tests -> Stage 2 -> Stage 1 (forecast) -> Stage 3 (forecast)
-> Stage 4 -> Stage 5 if allowed."""
import os
import sys

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[_v] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dpdel import env  # noqa: E402

PRIORITY = env.lower_priority()

import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dpdel import accounting_v3 as av  # noqa: E402
from dpdel import attacks_k, b1, b2, b3, b5, couple_v2, data, data_b5, deletion, downstream as dsm, metrics  # noqa: E402
from dpdel import mst_pub, opt_sigma, synth, synth_bn  # noqa: E402
from dpdel import mst_real as mr  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.environ.get("DPDEL_OUT") or os.path.join(ROOT, "results", "campaign_b5")
os.makedirs(os.path.join(OUT, "cache"), exist_ok=True)
CACHE = b3.Cache(os.path.join(OUT, "cache"))
SMOKE = os.environ.get("DPDEL_SMOKE") == "1"
TARGET, CAP = 60.0, 80.0
EPS = [1.0, 4.0]
LSTAR = float(av.lambda_star_persist())
LAMK = float(opt_sigma.lam_K(10))
b2.ENGINE, b2.ITERS = "RDA", 1000
FLAGS = dict(s1_seeds={"adult": [0, 1, 2, 3, 4], "bank-marketing": [0, 1, 2, 3, 4], "census-income": [0, 1, 2]}, s1_census=True,
             census_gbm=False, s1_k=10, s2_seeds=[0, 1, 2, 3, 4], s2_trials=2, s3_n=[2000, 10000, 50000],
             s3_kappa=[0, 0.25, 0.5, 0.75, 1.0], s3_seeds=[0, 1, 2, 3, 4], s3_eps4=True, s4_seeds=[0, 1, 2], s4_targets=30,
             s4_K=10, s5=True, s5_seeds=[0, 1, 2], n_decoys=20, opt_K=[1, 2, 3, 5, 8, 10, 15, 20, 30])
if SMOKE:
    b2.ITERS = 20
    FLAGS.update(s1_seeds={"adult": [0], "bank-marketing": [0], "census-income": [0]}, s2_seeds=[0], s2_trials=1, s3_n=[2000, 10000],
                 s3_kappa=[0, 1.0], s3_seeds=[0], s4_seeds=[0], s4_targets=4, s4_K=3, s5_seeds=[0], opt_K=[1, 2, 10])
REDUCTIONS, TESTS, SEC, STATE, EXH = [], [], {}, {}, []
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:6.2f} min] {m}", flush=True)


def run_tests(tag):
    t = time.time()
    p = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    last = (p.stdout.strip().splitlines() or ["?"])[-1]
    TESTS.append(dict(checkpoint=tag, result=last, returncode=p.returncode, sec=time.time() - t))
    log(f"pytest [{tag}]: {last}")
    if p.returncode:
        print(p.stdout[-3000:])
        raise SystemExit(f"tests failed at {tag}")


def save(rows, fn):
    pd.DataFrame(rows).to_csv(os.path.join(OUT, fn), index=False)


def rec_exh(stage, info):
    EXH.append(dict(stage=stage, exhaustions=info.get("exhaustions", 0), max_proposals_per_row=info.get("max_proposals_per_row", 0)))


def freqs(S, sizes, dom):
    one = np.concatenate([np.bincount(S[:, j], minlength=sizes[j]) / S.shape[0] for j in range(S.shape[1])])
    pc = synth.pair_counts(S, dom) / S.shape[0]
    return np.concatenate([one, pc[dom.mask]])


# ------------------------------------------------------------------ forecast / ladder
def forecast():
    f = STATE.get("fit_adult", 7.5)
    s1 = 0.0
    if not STATE.get("s1_done"):
        per = STATE.get("s1_adult_cell", 60.0)
        for ds, fac in (("bank-marketing", 1.2), ("census-income", 5.0)):
            if ds in STATE.get("s1_ds_done", set()) or (ds == "census-income" and not FLAGS["s1_census"]):
                continue
            s1 += per * fac * len(FLAGS["s1_seeds"][ds]) * 2
    s3 = 0.0
    if not STATE.get("s3_done"):
        e1 = STATE.get("s3_eps1_sec", 6 * 60.0)
        s3 = (0 if STATE.get("s3_eps1_done") else e1) + (e1 if FLAGS["s3_eps4"] else 0)
    s4 = 2 * len(FLAGS["s4_seeds"]) * (33 * f + 90)
    s5 = (2 * len(FLAGS["s5_seeds"]) * 7 * f + 30) if FLAGS["s5"] else 0.0
    return (time.time() - T0 + s1 + s3 + s4 + s5 + 150) / 60


LADDER = [("1: skip Stage 5", lambda: FLAGS.update(s5=False)),
          ("2: Stage 3 without eps = 4", lambda: FLAGS.update(s3_eps4=False)),
          ("3: Stage 1 without census", lambda: FLAGS.update(s1_census=False)),
          ("4: Stage 4 with seeds 0-1", lambda: FLAGS.update(s4_seeds=[0, 1]))]


def apply_ladder(where):
    fc = forecast()
    log(f"FORECAST ({where}) total = {fc:.1f} min (target {TARGET}, cap {CAP})")
    if not STATE.get("s1_done") and fc <= TARGET - 3 and not FLAGS["census_gbm"] and FLAGS["s1_census"]:
        FLAGS["census_gbm"] = True
        log("census GBM enabled (forecast allows)")
    for lab, fn in LADDER:
        if fc <= TARGET:
            break
        if any(r.startswith(lab) for r in REDUCTIONS):
            continue
        if lab.startswith("2") and STATE.get("s3_done"):
            continue
        if lab.startswith("3") and STATE.get("s1_done"):
            continue
        fn()
        REDUCTIONS.append(f"{lab} (forecast {fc:.1f} min, at {where})")
        fc = forecast()
        log(f"REDUCTION {lab} -> forecast {fc:.1f} min")


# ------------------------------------------------------------------ Stage 2: holdout domain
def stage2(rows):
    for di, nm in enumerate(("adult", "bank-marketing")):
        D = data_b5.load(nm)
        STATE[f"domain_report_{nm}"] = dict(clipped=sum(v.get("clipped", 0) for v in D["domain_report"].values()),
                                           to_other=sum(v.get("to_other", 0) for v in D["domain_report"].values()))
        spec = mr.Spec(D["sizes"]); cnt = spec.counts(D["X"]); key = deletion.RowKey(D["sizes"])
        dom = synth.Domain(D["sizes"]); pc = synth.pair_counts(D["X"], dom)
        X, Xt, n, d = D["X"], D["Xtest"], D["n"], D["d"]
        for eps in EPS:
            sg = mr.sigmas(eps, d)
            for seed in FLAGS["s2_seeds"]:
                b = [150, di, seed, int(eps)]
                t0 = time.time()
                st, s0, bf = b2.release(spec, cnt, sg, n, b + [0], b + [1])
                STATE.setdefault("fit_adult", bf)
                rid0 = f"s2_{nm}_e{eps:g}_s{seed}_base"
                CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0, extra=dict(domain="holdout"))
                for t in range(FLAGS["s2_trials"]):
                    xi = int(np.random.default_rng(b + [2, t]).integers(n)); x = X[xi]
                    c_real2 = synth.remove_record(pc, x, dom)
                    regen = None
                    for mi, lab in enumerate(("REGEN", "OURS-1")):
                        reuse = (regen["meas"], regen["model"]) if lab == "OURS-1" else None
                        new, info = b5.delete(spec, st, x[None], "REGEN" if lab == "REGEN" else "OURS", sg, 1.0, b + [4, t, 0], b + [5, t, mi], reuse=reuse)
                        if lab == "REGEN":
                            regen = new
                        rec_exh("stage2", info)
                        CACHE.put(f"{rid0}_t{t}_{lab}", new, kind="fresh" if lab == "REGEN" else "coupled", seed_samp=b + [5, t, mi],
                                  state_samp=info["rng_state_samp"], parent=rid0, deleted=[xi])
                        cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                        rows.append(dict(dataset=nm, eps=eps, seed=seed, trial=t, method=lab, churn_multiset=cm,
                                         marg_tv=metrics.pairwise_tv(new["S"], c_real2, dom), tstr_acc=metrics.tstr(new["S"], Xt, D["sizes"], D["target"]),
                                         edges_shared=info["edges_shared"], exhaustions=info["exhaustions"]))
            log(f"  stage2 {nm} eps={eps:g} done")


# ------------------------------------------------------------------ Stage 1: downstream + 2x2 ablation
def stage1(DATA, rows):
    for di, nm in enumerate(("adult", "bank-marketing", "census-income")):
        if nm == "census-income" and not FLAGS["s1_census"]:
            continue
        tds = time.time()
        D = DATA[nm]
        spec = mr.Spec(D["sizes"]); cnt = spec.counts(D["X"]); key = deletion.RowKey(D["sizes"]); dom = synth.Domain(D["sizes"])
        X, H, n, d, sz, tg = D["X"], D["Xtest"], D["n"], D["d"], D["sizes"], D["target"]
        scale = dsm.h_scale(H, sz, tg)
        yH = H[:, tg]
        gbm = nm != "census-income" or FLAGS["census_gbm"]
        for eps in EPS:
            sg = mr.sigmas(eps, d)
            for seed in FLAGS["s1_seeds"][nm]:
                b = [160, di, seed, int(eps)]
                st, s0, bf = b2.release(spec, cnt, sg, n, b + [0], b + [1])
                CACHE.put(f"s1_{nm}_e{eps:g}_s{seed}_S0", st, kind="fresh", seed_samp=b + [1], state_samp=s0)
                B = np.random.default_rng(b + [2]).choice(n, FLAGS["s1_k"], replace=False)
                XB = X[B]
                sets = {}
                reg, ri = b5.delete(spec, st, XB, "REGEN", sg, 1.0, b + [3], b + [4, 0])
                our, oi = b5.delete(spec, st, XB, "OURS", sg, 1.0, b + [3], b + [4, 1], reuse=(reg["meas"], reg["model"]))
                ari, ai = b5.delete(spec, st, XB, "AR-IND", sg, LSTAR, b + [5], b + [4, 2])
                ol, li = b5.delete(spec, st, XB, "OURS", sg, LSTAR, b + [5], b + [4, 3], reuse=(ari["meas"], ari["model"]))
                for lab, (new, info) in (("REGEN", (reg, ri)), ("OURS-1", (our, oi)), ("AR-IND", (ari, ai)), ("OURS-lam*", (ol, li))):
                    rec_exh("stage1", info)
                    CACHE.put(f"s1_{nm}_e{eps:g}_s{seed}_{lab}", new, kind="coupled" if lab.startswith("OURS") else "fresh",
                              seed_samp=b + [4, ["REGEN", "OURS-1", "AR-IND", "OURS-lam*"].index(lab)], state_samp=info["rng_state_samp"],
                              parent=f"s1_{nm}_e{eps:g}_s{seed}_S0", deleted=B)
                    sets[lab] = (new["S"], info)
                Sres = st["model"].sample(n, np.random.default_rng(b + [6]))
                sets["RESAMPLE"] = (Sres, dict(replaced=None, edges_shared=np.nan, exhaustions=0))
                Xm = np.delete(X, B, axis=0)
                f0 = freqs(st["S"], sz, dom)
                base_models = {"lr": dsm.fit_lr(st["S"], sz, tg, scale)}
                if gbm:
                    base_models["gbm"] = dsm.fit_gbm(st["S"], sz, tg, seed)
                orac0 = {"lr": dsm.fit_lr(X, sz, tg, scale)}
                if gbm:
                    orac0["gbm"] = dsm.fit_gbm(X, sz, tg, seed)
                pred0 = {m: dsm.predict(mod, H, sz, tg, scale if m == "lr" else None) for m, mod in base_models.items()}
                beta0 = dsm.coef(base_models["lr"])
                for lab, (S1, info) in list(sets.items()) + [("ORACLE", (Xm, dict(replaced=None, edges_shared=np.nan, exhaustions=0)))]:
                    if lab == "ORACLE":
                        ref_pred = {m: dsm.predict(mod, H, sz, tg, scale if m == "lr" else None) for m, mod in orac0.items()}
                        ref_beta, ref_f = dsm.coef(orac0["lr"]), freqs(X, sz, dom)
                        cm = np.nan
                    else:
                        ref_pred, ref_beta, ref_f = pred0, beta0, f0
                        cm = deletion.churn_and_removed(st["S"], S1, info["replaced"], key)[0]
                    f1 = freqs(S1, sz, dom)
                    row = dict(dataset=nm, eps=eps, seed=seed, method=lab, churn_multiset=cm, edges_shared=info.get("edges_shared", np.nan),
                               report_drift_max=float(np.abs(f1 - ref_f).max()), report_drift_mean=float(np.abs(f1 - ref_f).mean()),
                               exhaustions=info.get("exhaustions", 0), gbm=gbm)
                    for m in ref_pred:
                        mod = dsm.fit_lr(S1, sz, tg, scale) if m == "lr" else dsm.fit_gbm(S1, sz, tg, seed)
                        yh, p = dsm.predict(mod, H, sz, tg, scale if m == "lr" else None)
                        row[f"pfr_{m}"] = float(np.mean(yh != ref_pred[m][0]))
                        row[f"pd_{m}"] = float(np.mean(np.abs(p - ref_pred[m][1])))
                        for k_, v in dsm.utility(yh, p, yH).items():
                            row[f"{k_}_{m}"] = v
                        if m == "lr":
                            b1_ = dsm.coef(mod)
                            row["coef_drift_lr"] = float(np.linalg.norm(b1_ - ref_beta) / np.linalg.norm(ref_beta)) if (b1_ is not None and ref_beta is not None) else np.nan
                    rows.append(row)
                log(f"  stage1 {nm} eps={eps:g} seed={seed} done")
        STATE.setdefault("s1_ds_done", set()).add(nm)
        save(rows, "downstream_trials.csv")
        if nm == "adult":
            STATE["s1_adult_cell"] = (time.time() - tds) / (2 * len(FLAGS["s1_seeds"]["adult"]))
            apply_ladder("after Stage 1 first dataset")


# ------------------------------------------------------------------ Stage 3: controlled persistence (synth_bn)
def stage3(rows, eps):
    T = synth_bn.true_tree()
    spec = mr.Spec(synth_bn.SIZES)
    cells = synth_bn.all_cells()
    key = deletion.RowKey(synth_bn.SIZES)
    sg = mst_pub.sigmas(eps, synth_bn.D)
    e = int(eps)
    for n in FLAGS["s3_n"]:
        for seed in FLAGS["s3_seeds"]:
            X = synth_bn.sample(T, n, [170, n, seed])
            cnt = spec.counts(X)
            m0meas = mst_pub.measure_fixed(spec, cnt, T["W0"], sg, np.random.default_rng([171, n, seed, e]))
            m0 = b2.fit(spec, m0meas, sg)
            S0 = m0.sample(n, np.random.default_rng([172, n, seed, e]))
            lp0 = m0.logp(S0)
            B = np.random.default_rng([173, n, seed]).choice(n, 10, replace=False)
            cnt2 = spec.sub(cnt, X[B])
            for kappa in FLAGS["s3_kappa"]:
                W1, k = synth_bn.workload_W1(T["W0"], kappa, [174, n, seed, int(round(100 * kappa))])
                meas1 = mst_pub.measure_fixed(spec, cnt2, W1, sg, np.random.default_rng([175, n, seed, e, int(round(100 * kappa))]))
                m1 = b2.fit(spec, meas1, sg)
                tv = synth_bn.exact_tv(m0, m1, cells)
                S1 = m1.sample(n, np.random.default_rng([176, n, seed, e, int(round(100 * kappa))]))
                cr = deletion.churn_and_removed(S0, S1, None, key)[0]
                So, _, rep, st_ = couple_v2.couple(S0, lp0, m0, m1, np.random.default_rng([177, n, seed, e, int(round(100 * kappa))]))
                rec_exh("stage3", st_)
                co = deletion.churn_and_removed(S0, So, rep, key)[0]
                base = dict(eps=eps, n=n, seed=seed, kappa=kappa, kept_edges=k, realised_kappa=k / 9)
                rows.append(dict(base, method="REGEN", churn_multiset=cr, tv=tv, N_tv=n * tv))
                rows.append(dict(base, method="OURS-1", churn_multiset=co, tv=tv, N_tv=n * tv, replaced=int(rep.size), exhaustions=st_["exhaustions"]))
                if n == 10000:
                    mh = mst_pub.measure_refresh(spec, cnt2, m0meas, W1, sg, 0.5, np.random.default_rng([178, n, seed, e, int(round(100 * kappa))]))
                    mlh = b2.fit(spec, mh, sg)
                    tvh = synth_bn.exact_tv(m0, mlh, cells)
                    Sh, _, reph, sth = couple_v2.couple(S0, lp0, m0, mlh, np.random.default_rng([179, n, seed, e, int(round(100 * kappa))]))
                    rec_exh("stage3", sth)
                    rows.append(dict(base, method="OURS-0.5", churn_multiset=deletion.churn_and_removed(S0, Sh, reph, key)[0], tv=tvh,
                                     N_tv=n * tvh, replaced=int(reph.size), exhaustions=sth["exhaustions"]))
            log(f"  stage3 eps={eps:g} n={n} seed={seed} done")
        save(rows, "persistence_trials.csv")


# ------------------------------------------------------------------ Stage 4: long horizon (MST-PUB)
def stage4(D, rows, arows):
    spec = mr.Spec(D["sizes"]); cnt = spec.counts(D["X"]); key = deletion.RowKey(D["sizes"]); dom = synth.Domain(D["sizes"])
    X, H, n, d, sz, tg = D["X"], D["Xtest"], D["n"], D["d"], D["sizes"], D["target"]
    scale = dsm.h_scale(H, sz, tg)
    K = FLAGS["s4_K"]; R = K + 1
    edges = mst_pub.select_tree_public(spec, H)
    STATE["s4_tree"] = str(edges)
    lossOPT, S_opt = opt_sigma.opt_sigma(K)
    configs = {"I": np.eye(R), "AR": opt_sigma.ar1(R, opt_sigma.lam_K(K)), "OPT": S_opt}
    P = opt_sigma.patterns(R)
    worst = {c: float(opt_sigma.losses(S, P).max()) for c, S in configs.items()}
    tsel = [t for t in (0, 1, 2, 5, 10) if t <= K]
    for eps in EPS:
        sg = mst_pub.sigmas(eps, d)
        for seed in FLAGS["s4_seeds"]:
            e = int(eps)
            g = np.random.default_rng([180, seed])
            perm = g.permutation(n)
            sybils = perm[:K]
            targets = perm[K:K + FLAGS["s4_targets"]]
            decoys = [b1.exch_decoys(np.random.default_rng([182, seed, j]), H.shape[0], FLAGS["n_decoys"]) for j in range(len(targets))]
            cnts = [spec.sub(cnt, X[sybils[:t]]) if t else cnt for t in range(R)]
            Dt_counts_real = [synth.pair_counts(np.delete(X, sybils[:t], axis=0), dom) for t in range(R)]
            models, meas = {}, {}
            for ci, (cname, S) in enumerate(configs.items()):
                paths = mst_pub.noise_paths(spec, edges, S, sg, np.random.default_rng([183, seed, e, ci]))
                meas[cname] = [mst_pub.measurements(spec, cnts[t], paths, t) for t in range(R)]
                models[cname] = [mst_pub.fit(spec, meas[cname][t], sg) for t in range(R)]
            meths = [("REGEN", "I", False), ("OURS-1", "I", True), ("AR-lamK", "AR", True), ("OPT-Sigma", "OPT", True)]
            for mi, (lab, cname, coupled) in enumerate(meths):
                ms = models[cname]
                S0 = ms[0].sample(n, np.random.default_rng([184, seed, e, ["I", "AR", "OPT"].index(cname)]))
                Scur, lpcur = S0, ms[0].logp(S0)
                kS0 = key(S0)
                prev_lr = dsm.fit_lr(S0, sz, tg, scale)
                prev_pred = dsm.predict(prev_lr, H, sz, tg, scale)
                for t in range(R):
                    if t == 0:
                        Snew, rep, upd = S0, np.arange(0), 0.0
                    elif coupled:
                        Snew, lpn, rep, stc = couple_v2.couple(Scur, lpcur, ms[t - 1], ms[t], np.random.default_rng([185, seed, e, mi, t]))
                        rec_exh("stage4", stc)
                        upd = deletion.churn_and_removed(Scur, Snew, rep, key)[0]
                        lpcur = lpn
                    else:
                        Snew = ms[t].sample(n, np.random.default_rng([186, seed, e, t]))
                        upd = deletion.churn_and_removed(Scur, Snew, None, key)[0]
                        lpcur = ms[t].logp(Snew)
                    cum = 1 - deletion.ms_intersection(kS0, key(Snew)) / n
                    lr = dsm.fit_lr(Snew, sz, tg, scale) if t else prev_lr
                    pred = dsm.predict(lr, H, sz, tg, scale)
                    rows.append(dict(eps=eps, seed=seed, method=lab, t=t, update_churn=upd, cum_churn=cum,
                                     marg_tv=metrics.pairwise_tv(Snew, Dt_counts_real[t], dom), tstr_acc=metrics.tstr(Snew, H, sz, tg),
                                     pfr_lr=float(np.mean(pred[0] != prev_pred[0])) if t else np.nan,
                                     pd_lr=float(np.mean(np.abs(pred[1] - prev_pred[1]))) if t else np.nan,
                                     worst_loss_rho=worst[cname], worst_eps=av.eps(worst[cname] * sg["rho"]), rho=sg["rho"]))
                    prev_pred, Scur = pred, Snew
                CACHE.put(f"s4_e{eps:g}_s{seed}_{lab}_t{K}", dict(meas=meas[cname][K], model=ms[K], S=Scur), kind="fresh" if not coupled else "coupled",
                          seed_samp=None, state_samp=None, extra=dict(note="final release; rows regenerate by replaying the chain from the seeds"))
            # A-REM over releases (measurements only)
            rests = [[spec.sub(cnts[s], X[ti][None]) for s in range(R)] for ti in targets]
            tg_rows = X[targets]
            null_cnts = [spec.sub(cnts[s], tg_rows) for s in range(R)]
            for ci, (cname, S) in enumerate(configs.items()):
                null_paths = mst_pub.noise_paths(spec, edges, S, sg, np.random.default_rng([187, seed, e, ci]))
                null_meas = [mst_pub.measurements(spec, null_cnts[s], null_paths, s) for s in range(R)]
                for j, ti in enumerate(targets):
                    C = np.vstack([X[ti][None], H[decoys[j]]])
                    for t in tsel:
                        rt = attacks_k.rho_t(sg["rho"], S, t)
                        cg, crg = attacks_k.ceilings(rt)
                        arows.append(dict(eps=eps, seed=seed, config=cname, target=int(ti), t=t,
                                          pick=attacks_k.pick(attacks_k.scores(spec, meas[cname], rests[j], C, sg, S, t)),
                                          rho_t_u=rt / sg["rho"], ceil_gauss=cg, ceil_rig=crg, kind="member"))
                    tn = tsel[-1]
                    arows.append(dict(eps=eps, seed=seed, config=cname, target=int(ti), t=tn,
                                      pick=attacks_k.pick(attacks_k.scores(spec, null_meas, null_cnts, C, sg, S, tn)), kind="null"))
            log(f"  stage4 eps={eps:g} seed={seed} done")
            save(rows, "longhorizon_releases.csv"); save(arows, "arem_k_targets.csv")


# ------------------------------------------------------------------ Stage 5: deletion regimes (optional)
def stage5(D, rows):
    spec = mr.Spec(D["sizes"]); cnt = spec.counts(D["X"]); key = deletion.RowKey(D["sizes"])
    X, n, d = D["X"], D["n"], D["d"]
    fr = [np.bincount(X[:, j], minlength=D["sizes"][j]) / n for j in range(d)]
    logprod = sum(np.log(fr[j][X[:, j]]) for j in range(d))
    shares = [(j, v, fr[j][v]) for j in range(d) if j != D["target"] for v in range(D["sizes"][j]) if fr[j][v] > 0]
    for eps in EPS:
        sg = mr.sigmas(eps, d)
        for seed in FLAGS["s5_seeds"]:
            b = [190, seed, int(eps)]
            st, s0, _ = b2.release(spec, cnt, sg, n, b + [0], b + [1])
            for frac in (0.01, 0.10):
                k = int(round(frac * n))
                j, v, sh = min(shares, key=lambda z: abs(z[2] - frac))
                regimes = {"RANDOM": np.random.default_rng(b + [2, int(frac * 100)]).choice(n, k, replace=False),
                           "RARE": np.argsort(logprod, kind="stable")[:k],
                           "COHORT": np.flatnonzero(X[:, j] == v)}
                for ri, (rg, B) in enumerate(regimes.items()):
                    regen = None
                    for mi, lab in enumerate(("REGEN", "OURS-1")):
                        reuse = (regen["meas"], regen["model"]) if lab == "OURS-1" else None
                        new, info = b5.delete(spec, st, X[B], "REGEN" if lab == "REGEN" else "OURS", sg, 1.0, b + [3, ri, int(frac * 100)],
                                              b + [4, ri, int(frac * 100), mi], reuse=reuse)
                        if lab == "REGEN":
                            regen = new
                        rec_exh("stage5", info)
                        rows.append(dict(eps=eps, seed=seed, regime=rg, frac=frac, deleted=len(B), actual_frac=len(B) / n, method=lab,
                                         cohort=f"{D['cols'][j]}={D['levels'][j][v]}" if rg == "COHORT" else "",
                                         churn_multiset=deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)[0],
                                         edges_shared=info["edges_shared"], exhaustions=info["exhaustions"]))
            log(f"  stage5 eps={eps:g} seed={seed} done")
            save(rows, "regimes_trials.csv")


# ------------------------------------------------------------------ main
def main():
    log(f"priority {PRIORITY}; python {sys.version.split()[0]}; smoke={SMOKE}; real MST {b2.ENGINE}-{b2.ITERS}; lambda* {LSTAR:.6f}; "
        f"lambda_K(10) {LAMK:.6f}; GBM {dsm.GBM_NAME}")
    t = time.time(); ov = []
    for K in FLAGS["opt_K"]:
        R = K + 1
        P = opt_sigma.patterns(R)
        va = float(opt_sigma.losses(opt_sigma.ar1(R, opt_sigma.lam_K(K)), P).max())
        vo, S = opt_sigma.opt_sigma(K)
        ov.append(dict(K=K, regeneration=R, tree=float(opt_sigma.best_tree(K)[1]), ar1_lamK=va, lam_K=float(opt_sigma.lam_K(K)),
                       opt_sigma=float(vo), dual_lower_bound=float(opt_sigma.dual_lower_bound(K)) if K <= 10 else np.nan,
                       mean_lag1_corr_opt=float(np.mean(np.diag(S, 1)))))
    save(ov, "opt_sigma_values.csv"); SEC["opt_sigma_table"] = time.time() - t
    log("opt_sigma table: " + ", ".join(f"K={r['K']}: AR {r['ar1_lamK']:.3f} OPT {r['opt_sigma']:.3f}" for r in ov))
    run_tests("start")
    DATA = {nm: data.load(nm) for nm in ["adult", "bank-marketing"]}
    for nm in DATA:
        DATA[nm]["name"] = nm
    DATA["census-income"] = b1.load_large()
    t = time.time(); r2 = []; stage2(r2); save(r2, "domain_holdout_trials.csv"); SEC["stage2"] = time.time() - t
    t = time.time(); r1 = []; stage1(DATA, r1); save(r1, "downstream_trials.csv"); SEC["stage1"] = time.time() - t; STATE["s1_done"] = True
    t = time.time(); r3 = []
    t3 = time.time(); stage3(r3, 1.0); STATE["s3_eps1_sec"] = time.time() - t3; STATE["s3_eps1_done"] = True
    apply_ladder("after Stage 3 eps=1")
    if FLAGS["s3_eps4"]:
        stage3(r3, 4.0)
    save(r3, "persistence_trials.csv"); SEC["stage3"] = time.time() - t; STATE["s3_done"] = True
    t = time.time()
    r4, a4 = [], []
    stage4(DATA["adult"], r4, a4); save(r4, "longhorizon_releases.csv"); save(a4, "arem_k_targets.csv"); SEC["stage4"] = time.time() - t
    remaining = CAP - (time.time() - T0) / 60 - 2.5
    if FLAGS["s5"] and remaining >= 12:
        t = time.time(); r5 = []; stage5(DATA["adult"], r5); save(r5, "regimes_trials.csv"); SEC["stage5"] = time.time() - t
    else:
        REDUCTIONS.append(f"Stage 5 not started ({'skipped by ladder' if not FLAGS['s5'] else f'only {remaining:.1f} min left under the cap'})")
        log(REDUCTIONS[-1])
    run_tests("end")
    save(EXH, "coupling_exhaustions.csv")
    total = (time.time() - T0) / 60
    meta = dict(command="python experiments/run_campaign_b5.py", interpreter=sys.executable, python=sys.version.split()[0],
                priority=PRIORITY, smoke=SMOKE, total_min=total, stage_min={k: v / 60 for k, v in SEC.items()}, reductions=REDUCTIONS,
                tests=TESTS, flags=FLAGS, lambda_star=LSTAR, lambda_K=LAMK, gbm=dsm.GBM_NAME, engine=b2.ENGINE, iters=b2.ITERS,
                exhaustions_total=int(sum(e["exhaustions"] for e in EXH)), couplings=len(EXH),
                max_proposals_per_row=int(max([e["max_proposals_per_row"] for e in EXH] or [0])),
                state={k: (v if isinstance(v, (int, float, str, dict)) else str(v)) for k, v in STATE.items()})
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=2, default=str)
    log(f"ALL DONE in {total:.2f} min")


if __name__ == "__main__":
    main()
