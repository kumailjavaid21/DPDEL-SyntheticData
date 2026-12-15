"""dpdel campaign block 3 -- python experiments/run_campaign_b3.py  (outputs -> results/campaign_b3)
Order: (hashes done before) -> tests -> mushroom fit probe -> Stage 1 (forecast after first dataset) -> Stage 2
(forecast) -> Stage 3 -> Stage 4 -> Stage 5 -> Stage 6."""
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
from dpdel import attacks, b1, b2, b3, data, deletion, metrics, synth  # noqa: E402
from dpdel import mst_real as mr  # noqa: E402
from dpdel import privbayes as pb  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.environ.get("DPDEL_OUT") or os.path.join(ROOT, "results", "campaign_b3")
os.makedirs(OUT, exist_ok=True)
CACHE = b3.Cache(os.path.join(OUT, "cache"))
SMOKE = os.environ.get("DPDEL_SMOKE") == "1"
TARGET, CAP = 75.0, 90.0
EPS = [1.0, 4.0]
LSTAR = float(av.lambda_star_persist())
LSTAR_PB = pb.lambda_star_pb()
b2.ENGINE, b2.ITERS = "RDA", 1000
b2.fit = b3.fit_mst  # behind-flag override: identical to b2.fit except the 1-cell-table Lipschitz case (mushroom)
FLAGS = dict(s1_seeds=list(range(10)), s1_trials=3, s2_seeds=list(range(10)), s2_trials=2, s3_seeds=list(range(10)),
             s3_trials=5, s3_k=10, s4_seeds={"adult": [5, 6, 7, 8, 9], "bank-marketing": [5, 6, 7, 8, 9],
                                             "electricity": list(range(5, 20)), "census-income": [5, 6, 7, 8, 9]},
             s4_trials={"adult": 2, "bank-marketing": 2, "electricity": 2, "census-income": 1}, s5_requests=30,
             s6=True, s6_seeds=[2, 3], s6_trials=2, n_decoys=20, iters=1000, engine="RDA")
if SMOKE:
    b2.ITERS = 20
    FLAGS.update(s1_seeds=[0], s1_trials=1, s2_seeds=[0], s2_trials=1, s3_seeds=[0], s3_trials=1,
                 s4_seeds={"adult": [5], "bank-marketing": [5], "electricity": [5], "census-income": [5]},
                 s4_trials={"adult": 1, "bank-marketing": 1, "electricity": 1, "census-income": 1}, s5_requests=4,
                 s6_seeds=[2], s6_trials=1, iters=20)
REDUCTIONS, TESTS, SEC, STATE = [], [], {}, {}
T0 = time.time()
FIT = {"adult": 7.5, "bank-marketing": 9.3, "electricity": 3.8, "census-income": 19.0, "mushroom": 8.3}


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


def mst_acct(kind, lam, sh, rho, d):
    rd, rr = av.rho_two(kind, lam, sh, rho, d)
    wd, wr = av.rho_two_worst(kind, lam, rho, d)
    return rd, rr, wd, wr


def adict(rd, rr, wd, wr, rho):
    return dict(rho_del=rd, rho_rem=rr, rho_del_worst=wd, rho_rem_worst=wr, rho_del_u=rd / rho, rho_rem_u=rr / rho,
                rho_del_worst_u=wd / rho, rho_rem_worst_u=wr / rho, eps_del=av.eps(rd), eps_rem=av.eps(rr),
                eps_del_worst=av.eps(wd), eps_rem_worst=av.eps(wr))


# ------------------------------------------------------------------ forecast / ladder
def forecast():
    f = FIT
    s1 = 0.0
    if not STATE.get("s1_done"):
        per = STATE["s1_adult_sec"] / 10
        fac = {"bank-marketing": 1.0, "electricity": 0.6, "census-income": 30.0, "mushroom": 0.4}  # from the smoke run
        for ds, fc in fac.items():
            if ds not in STATE.get("s1_ds_done", set()):
                s1 += per * fc * len(FLAGS["s1_seeds"]) + (60 if ds == "census-income" else 0)
    s2 = 0.0 if STATE.get("s2_done") else 2 * len(FLAGS["s2_seeds"]) * (1 + 2 * FLAGS["s2_trials"]) * f["mushroom"] * 1.1
    s3 = len(FLAGS["s3_seeds"]) * (f["adult"] * (1 + 2 * FLAGS["s3_trials"]) + 3 * FLAGS["s3_trials"])
    s4 = 0.0
    for ds, seeds in FLAGS["s4_seeds"].items():
        tr = FLAGS["s4_trials"][ds]
        over = 12.0 if ds == "census-income" else 2.0
        s4 += 2 * len(seeds) * (f[ds] * (1 + tr) + tr * over)
    s5 = 2 * (f["adult"] * 38 + 30)
    s6 = (2 * len(FLAGS["s6_seeds"]) * f["adult"] * (1 + 5 * FLAGS["s6_trials"])) if FLAGS["s6"] else 0.0
    return (time.time() - T0 + s1 + s2 + s3 + s4 + s5 + s6 + 90) / 60


LADDER = [("1: drop Stage 6", lambda: FLAGS.update(s6=False)),
          ("2: Stage 4 electricity with seeds 5-14", lambda: FLAGS["s4_seeds"].update(electricity=list(range(5, 15)))),
          ("3: Stage 3 with 4 trials per seed", lambda: FLAGS.update(s3_trials=4)),
          ("4: Stage 1 with seeds 0-4", lambda: FLAGS.update(s1_seeds=[0, 1, 2, 3, 4]))]


def apply_ladder(where):
    fc = forecast()
    log(f"FORECAST ({where}) total = {fc:.1f} min (target {TARGET}, cap {CAP})")
    for lab, fn in LADDER:
        if fc <= TARGET:
            break
        if any(r.startswith(lab) for r in REDUCTIONS):
            continue
        if lab.startswith("4") and STATE.get("s1_done"):
            REDUCTIONS.append(f"{lab}: not applicable (Stage 1 complete)")
            continue
        fn()
        REDUCTIONS.append(f"{lab} (forecast {fc:.1f} min, at {where})")
        fc = forecast()
        log(f"REDUCTION {lab} -> forecast {fc:.1f} min")


# ------------------------------------------------------------------ Stage 1: PrivBayes grid
def stage1(DATA, rows):
    M = [("REGEN", "REGEN", 1.0), ("OURS-1", "OURS", 1.0), ("SUBTRACT", "SUBTRACT", 0.0), ("OURS-lam*PB", "OURS", LSTAR_PB)]
    for di, ds in enumerate(("adult", "bank-marketing", "electricity", "census-income", "mushroom")):
        t_ds = time.time()
        D = DATA[ds]
        X, Xt, n, d = D["X"], D["Xtest"], D["n"], D["d"]
        tp = time.time()
        pbd = pb.PBData(X, D["sizes"])
        pre = time.time() - tp
        key = deletion.RowKey(D["sizes"])
        dom = synth.Domain(D["sizes"])
        pc = synth.pair_counts(X, dom)
        for eps in EPS:
            sg = pb.sigmas(eps, d, n)
            for seed in FLAGS["s1_seeds"]:
                b = [80, di, seed, int(eps)]
                st, s0, bf = pb.release(pbd, sg, n, b + [0], b + [1])
                rid0 = f"s1_pb_{ds}_e{eps:g}_s{seed}_base"
                CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0, extra=dict(seed_meas=b + [0], synth="PrivBayes"))
                freqs = attacks.marg_freqs(st["S"], D["sizes"])
                for t in range(FLAGS["s1_trials"]):
                    ix, ir = np.random.default_rng(b + [2, t]).choice(n, 2, replace=False)
                    x, r = X[ix], X[ir]
                    dec = b1.exch_decoys(np.random.default_rng(b + [3, t]), Xt.shape[0], FLAGS["n_decoys"])
                    Cx, Cr = np.vstack([x[None], Xt[dec]]), np.vstack([r[None], Xt[dec]])
                    c_real2 = synth.remove_record(pc, x, dom)
                    regen = None
                    for mi, (lab, kind, lam) in enumerate(M):
                        sm = b + [4, t, 0] if lab in ("REGEN", "OURS-1") else b + [4, t, mi]
                        ss = b + [5, t, mi]
                        reuse = (regen["meas"], regen["model"]) if lab == "OURS-1" else None
                        new, info = pb.delete(pbd, st, x[None], kind, sg, lam, sm, ss, reuse=reuse, couple_fn=mr.couple)
                        if lab == "REGEN":
                            regen = new
                        CACHE.put(f"{rid0}_t{t}_{lab}", new, kind="fresh" if kind == "REGEN" else "coupled", seed_samp=ss,
                                  state_samp=info["rng_state_samp"], parent=rid0, deleted=[ix], decoys=dec,
                                  extra=dict(seed_meas=sm, lam=lam, method=lab, synth="PrivBayes"))
                        cm, R = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                        s1_, s2_ = attacks.scores(R, freqs, Cx)
                        sw = pb.amarg_w(pbd, st["meas"], new["meas"], x[None], x[None], Cx, sg, kind, lam)
                        r1, r2 = pb.arem(pbd, st["meas"], new["meas"], r[None], np.vstack([x, r]), Cr, sg, kind, lam)
                        rd, rr = pb.rho_two(kind, lam, info["shared"], sg["rho"], d)
                        wd, wr = pb.rho_two_worst(kind, lam, sg["rho"], d)
                        row = dict(dataset=ds, eps=eps, seed=seed, trial=t, method=lab, lam=lam, n=n, d=d, churn_multiset=cm,
                                   shared=info["shared"], frac_shared=info["shared"] / d,
                                   pick_syn1=b1.pick_rates(s1_, 1)[0], pick_syn2=b1.pick_rates(s2_, 1)[0],
                                   pick_marg_w=b1.pick_rates(sw, 1)[0], pick_rem1=b1.pick_rates(r1, 1)[0],
                                   pick_rem2=b1.pick_rates(r2, 1)[0],
                                   ceil_del_rig=b1.ceil_rigorous(rd), ceil_del_gauss=b1.ceil_gauss(rd),
                                   ceil_rem1_rig=b1.ceil_rigorous(sg["rho"]), ceil_rem1_gauss=b1.ceil_gauss(sg["rho"]),
                                   ceil_rem2_rig=b1.ceil_rigorous(rr), ceil_rem2_gauss=b1.ceil_gauss(rr), rho=sg["rho"],
                                   select_sec=info["select_sec"], fit_sec=info["fit_sec"], sample_couple_sec=info["couple_sec"],
                                   marg_tv=np.nan, tstr_acc=np.nan, **adict(rd, rr, wd, wr, sg["rho"]))
                        if lab != "SUBTRACT":
                            row["marg_tv"] = metrics.pairwise_tv(new["S"], c_real2, dom)
                            row["tstr_acc"] = metrics.tstr(new["S"], Xt, D["sizes"], D["target"])
                        rows.append(row)
            log(f"  stage1 PB {ds} eps={eps:g} done ({len(FLAGS['s1_seeds'])} seeds)")
        STATE.setdefault("s1_ds_done", set()).add(ds)
        save(rows, "pb_trials.csv")
        log(f"  stage1 PB {ds}: {time.time() - t_ds:.0f}s (precompute {pre:.0f}s)")
        if ds == "adult":
            STATE["s1_adult_sec"] = (time.time() - t_ds) / len(FLAGS["s1_seeds"]) * 10
            apply_ladder("after Stage 1 first dataset")


# ------------------------------------------------------------------ Stage 2: mushroom on real MST
def stage2(D, rows):
    spec = mr.Spec(D["sizes"])
    cnt = spec.counts(D["X"])
    key = deletion.RowKey(D["sizes"])
    dom = synth.Domain(D["sizes"])
    pc = synth.pair_counts(D["X"], dom)
    X, Xt, n, d = D["X"], D["Xtest"], D["n"], D["d"]
    for eps in EPS:
        sg = mr.sigmas(eps, d)
        for seed in FLAGS["s2_seeds"]:
            b = [90, seed, int(eps)]
            st, s0, bf = b2.release(spec, cnt, sg, n, b + [0], b + [1])
            rid0 = f"s2_mushroom_e{eps:g}_s{seed}_base"
            CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0, extra=dict(seed_meas=b + [0], engine=b2.ENGINE))
            freqs = attacks.marg_freqs(st["S"], D["sizes"])
            for t in range(FLAGS["s2_trials"]):
                xi = int(np.random.default_rng(b + [2, t]).integers(n))
                x = X[xi]
                dec = b1.exch_decoys(np.random.default_rng(b + [3, t]), Xt.shape[0], FLAGS["n_decoys"])
                C = np.vstack([x[None], Xt[dec]])
                c_mx = spec.sub(cnt, x[None])
                c_real2 = synth.remove_record(pc, x, dom)
                regen = None
                for mi, (lab, kind) in enumerate((("REGEN", "REGEN"), ("OURS-1", "OURS"), ("SUBTRACT", "SUBTRACT"))):
                    sm = b + [4, t, 0] if lab in ("REGEN", "OURS-1") else b + [4, t, mi]
                    reuse = (regen["meas"], regen["model"]) if lab == "OURS-1" else None
                    new, info = b2.delete(spec, st, x[None], kind, sg, 1.0 if kind != "SUBTRACT" else 0.0, sm, b + [5, t, mi], reuse=reuse)
                    if lab == "REGEN":
                        regen = new
                    CACHE.put(f"{rid0}_t{t}_{lab}", new, kind="fresh" if kind == "REGEN" else "coupled", seed_samp=b + [5, t, mi],
                              state_samp=info["rng_state_samp"], parent=rid0, deleted=[xi], decoys=dec, extra=dict(method=lab))
                    cm, R = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                    s1_, s2_ = attacks.scores(R, freqs, C)
                    sw = mr.amarg_w(spec, st["meas"], new["meas"], c_mx, c_mx, C, sg, kind, 1.0)
                    rd, rr, wd, wr = mst_acct(kind, 1.0, info["edges_shared"], sg["rho"], d)
                    row = dict(dataset="mushroom", eps=eps, seed=seed, trial=t, method=lab, churn_multiset=cm,
                               edges_shared=info["edges_shared"], frac_edges_shared=info["edges_shared"] / (d - 1),
                               pick_syn1=b1.pick_rates(s1_, 1)[0], pick_syn2=b1.pick_rates(s2_, 1)[0],
                               pick_marg_w=b1.pick_rates(sw, 1)[0], ceil_del_rig=b1.ceil_rigorous(rd),
                               ceil_del_gauss=b1.ceil_gauss(rd), rho=sg["rho"], fit_sec=info["fit_sec"],
                               base_fit_sec=bf, couple_sec=info["couple_sec"], marg_tv=np.nan, tstr_acc=np.nan,
                               **adict(rd, rr, wd, wr, sg["rho"]))
                    if lab != "SUBTRACT":
                        row["marg_tv"] = metrics.pairwise_tv(new["S"], c_real2, dom)
                        row["tstr_acc"] = metrics.tstr(new["S"], Xt, D["sizes"], D["target"])
                    rows.append(row)
            log(f"  stage2 mushroom eps={eps:g} seed={seed} done")
        save(rows, "mushroom_mst.csv")


# ------------------------------------------------------------------ Stage 3: T6 at converged fits
def stage3(D, rows, trows):
    spec = mr.Spec(D["sizes"])
    cnt = spec.counts(D["X"])
    key = deletion.RowKey(D["sizes"])
    X, Xt, n, d = D["X"], D["Xtest"], D["n"], D["d"]
    eps = 4.0
    sg = mr.sigmas(eps, d)
    M = [("REGEN", "REGEN", 1.0), ("OURS-1", "OURS", 1.0), ("OURS-lam*", "OURS", LSTAR)]
    for seed in FLAGS["s3_seeds"]:
        b = [10, seed, 0, int(eps)]  # block 1 Stage 1 seeding (adult, eps 4): same base noise, batches and decoys
        st, s0, bf = b2.release(spec, cnt, sg, n, b + [0], b + [1])
        rid0 = f"s3_adult_e4_s{seed}_base"
        CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0, extra=dict(seed_meas=b + [0]))
        freqs = attacks.marg_freqs(st["S"], D["sizes"])
        edges_old = list(st["meas"]["edges"])
        for t in range(FLAGS["s3_trials"]):
            B = np.random.default_rng(b + [2, t]).choice(n, FLAGS["s3_k"], replace=False)
            dec = b1.exch_decoys(np.random.default_rng(b + [3, t]), Xt.shape[0], FLAGS["n_decoys"])
            C = np.vstack([X[B], Xt[dec]])
            k = len(B)
            regen = None
            for mi, (lab, kind, lam) in enumerate(M):
                sm = b + [4, t, 0] if lab in ("REGEN", "OURS-1") else b + [4, t, mi]
                reuse = (regen["meas"], regen["model"]) if lab == "OURS-1" else None
                new, info = b2.delete(spec, st, X[B], kind, sg, lam, sm, b + [5, t, mi], reuse=reuse)
                if lab == "REGEN":
                    regen = new
                CACHE.put(f"{rid0}_t{t}_{lab}", new, kind="fresh" if kind == "REGEN" else "coupled", seed_samp=b + [5, t, mi],
                          state_samp=info["rng_state_samp"], parent=rid0, deleted=B, decoys=dec, extra=dict(method=lab, lam=lam))
                rep = info["replaced"]
                cm, R = deletion.churn_and_removed(st["S"], new["S"], rep, key)
                drop = st["S"][rep] if rep is not None else deletion.ms_difference_rows(st["S"], new["S"], key)
                s1_, s2_ = attacks.scores(R, freqs, C)
                p1, p2 = b1.pick_rates(s1_, k), b1.pick_rates(s2_, k)
                pdp = b1.pick_rates(b1.adrop_prior_scores(spec, drop, st["S"], edges_old, C), k)
                rd, rr, wd, wr = mst_acct(kind, lam, info["edges_shared"], sg["rho"], d)
                for i in range(k):
                    rows.append(dict(dataset="adult", eps=eps, seed=seed, trial=t, method=lab, target=int(B[i]), pick_syn1=p1[i],
                                     pick_syn2=p2[i], pick_adrop=pdp[i], ceil_rigorous=b1.ceil_rigorous(rd),
                                     ceil_gauss=b1.ceil_gauss(rd), rho_del=rd))
                trows.append(dict(seed=seed, trial=t, method=lab, churn_multiset=cm, n_dropped=int(drop.shape[0]),
                                  edges_shared=info["edges_shared"], fit_sec=info["fit_sec"], **adict(rd, rr, wd, wr, sg["rho"])))
        log(f"  stage3 T6 seed={seed} done ({FLAGS['s3_trials']} trials)")
        save(rows, "t6_targets.csv")
        save(trows, "t6_trials.csv")


# ------------------------------------------------------------------ Stage 4: main table to 10 seeds (block 2 design)
def stage4(DATA, rows):
    for di, ds in enumerate(("adult", "bank-marketing", "electricity", "census-income")):
        D = DATA[ds]
        spec = mr.Spec(D["sizes"])
        cnt = spec.counts(D["X"])
        key = deletion.RowKey(D["sizes"])
        dom = synth.Domain(D["sizes"])
        pc = synth.pair_counts(D["X"], dom)
        X, Xt, n, d = D["X"], D["Xtest"], D["n"], D["d"]
        for eps in EPS:
            sg = mr.sigmas(eps, d)
            tc = time.time()
            for seed in FLAGS["s4_seeds"][ds]:
                b = [50, di, seed, int(eps)]  # identical to block 2 Stage 2
                st, s0, bf = b2.release(spec, cnt, sg, n, b + [0], b + [1])
                rid0 = f"s4_{ds}_e{eps:g}_s{seed}_base"
                CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0, extra=dict(seed_meas=b + [0]))
                for t in range(FLAGS["s4_trials"][ds]):
                    xi = int(np.random.default_rng(b + [2, t]).integers(n))
                    x = X[xi]
                    c_real2 = synth.remove_record(pc, x, dom)
                    regen = None
                    for mi, lab in enumerate(("REGEN", "OURS-1")):
                        reuse = (regen["meas"], regen["model"]) if lab == "OURS-1" else None
                        new, info = b2.delete(spec, st, x[None], "REGEN" if lab == "REGEN" else "OURS", sg, 1.0,
                                              b + [4, t, 0], b + [5, t, mi], reuse=reuse)
                        if lab == "REGEN":
                            regen = new
                        CACHE.put(f"{rid0}_t{t}_{lab}", new, kind="fresh" if lab == "REGEN" else "coupled", seed_samp=b + [5, t, mi],
                                  state_samp=info["rng_state_samp"], parent=rid0, deleted=[xi])
                        cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                        rows.append(dict(dataset=ds, eps=eps, seed=seed, trial=t, method=lab, n=n, d=d, churn_multiset=cm,
                                         churn_aligned=float(np.mean(np.any(new["S"] != st["S"], axis=1))),
                                         edges_shared=info["edges_shared"], frac_edges_shared=info["edges_shared"] / (d - 1),
                                         tstr_acc=metrics.tstr(new["S"], Xt, D["sizes"], D["target"]),
                                         marg_tv=metrics.pairwise_tv(new["S"], c_real2, dom), fit_sec=info["fit_sec"],
                                         base_fit_sec=bf, couple_sec=info["couple_sec"], source="block3"))
            log(f"  stage4 {ds} eps={eps:g}: {time.time() - tc:.0f}s ({len(FLAGS['s4_seeds'][ds])} seeds)")
            save(rows, "main10_new_trials.csv")


# ------------------------------------------------------------------ Stage 5: real-MST stream
def stage5(D, rows, srows):
    spec = mr.Spec(D["sizes"])
    cnt = spec.counts(D["X"])
    key = deletion.RowKey(D["sizes"])
    X, n, d = D["X"], D["n"], D["d"]
    NR = FLAGS["s5_requests"]
    bs = max(1, NR // 3)
    for eps in EPS:
        sg = mr.sigmas(eps, d)
        e = int(eps)
        st0, s0, _ = b2.release(spec, cnt, sg, n, [95, 0, e, 0], [95, 0, e, 1])
        CACHE.put(f"s5_e{eps:g}_base", st0, kind="fresh", seed_samp=[95, 0, e, 1], state_samp=s0)
        k0 = key(st0["S"])
        req = np.random.default_rng([95, e, 9]).choice(n, NR, replace=False)
        plans = [("(i) 30 singles lam=1", "OURS", 1.0, 1), ("(ii) 3x10 lam=1", "OURS", 1.0, bs),
                 ("(iii) 1x30 lam=1", "OURS", 1.0, NR), ("(iv) REGEN per request", "REGEN", 1.0, 1),
                 ("(v) 3x10 lam*", "OURS", LSTAR, bs)]
        fits_i = {}
        for si, (lab, kind, lam, b_) in enumerate(plans):
            st, hist, uc, deleted_at = st0, [set(st0["meas"]["edges"])], [], []
            for u0 in range(0, NR, b_):
                u = u0 // b_
                B = req[u0:u0 + b_]
                if lab.startswith("(iv)"):
                    sm, ss = [95, e, 1, u0], [95, e, 3, u0]
                    reuse = fits_i[u0]
                elif lab.startswith("(i)"):
                    sm, ss, reuse = [95, e, 1, u0], [95, e, 2, u0], None
                else:
                    sm, ss, reuse = [95, e, 10 + si, u0], [95, e, 20 + si, u0], None
                if kind == "REGEN":
                    # REGEN after request u0: fresh fit on D minus req[:u0+1] == (i)'s measurements (same rng) -> reuse
                    meas = mr.measure_fresh(spec, spec.sub(cnt, X[req[:u0 + b_]]), sg, np.random.default_rng(sm))
                    assert mr.same_meas(meas, reuse[0])
                    g = np.random.default_rng(ss)
                    gs = g.bit_generator.state
                    S = reuse[1].sample(n, g)
                    new = dict(cnt=spec.sub(cnt, X[req[:u0 + b_]]), meas=meas, model=reuse[1], S=S, lpS=reuse[1].logp(S))
                    info = dict(replaced=None, rng_state_samp=gs)
                else:
                    new, info = b2.delete(spec, st, X[B], kind, sg, lam, sm, ss)
                    if lab.startswith("(i)"):
                        fits_i[u0] = (new["meas"], new["model"])
                CACHE.put(f"s5_e{eps:g}_{si}_u{u}", new, kind="fresh" if kind == "REGEN" else "coupled", seed_samp=ss,
                          state_samp=info["rng_state_samp"], parent=f"s5_e{eps:g}_base" if u == 0 else f"s5_e{eps:g}_{si}_u{u - 1}",
                          deleted=B, extra=dict(strategy=lab))
                cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                uc.append(cm)
                hist.append(set(new["meas"]["edges"]))
                cum = 1 - deletion.ms_intersection(k0, key(new["S"])) / n
                rows.append(dict(eps=eps, strategy=lab, update=u + 1, requests_done=u0 + len(B), update_churn=cm, cum_churn=cum,
                                 edges_shared=len(hist[-1] & hist[-2])))
                st = new
            nrel = len(hist)
            rem = b3.mst_stream_rho(kind, lam, hist, sg["rho"], d)
            remw = b3.mst_stream_worst(kind, lam, nrel, sg["rho"], d)
            dels = [b3.mst_stream_rho(kind, lam, hist, sg["rho"], d, j_del=j) for j in range(1, nrel)]
            delw = [b3.mst_stream_worst(kind, lam, nrel, sg["rho"], d, j_del=j) for j in range(1, nrel)]
            srows.append(dict(eps=eps, strategy=lab, lam=lam, batch=b_, updates=nrel - 1, cum_churn=cum,
                              mean_update_churn=float(np.mean(uc)), rho=sg["rho"], rho_rem=rem, rho_rem_worst=remw,
                              rho_del_max=max(dels), rho_del_worst=max(delw), eps_rem=av.eps(rem), eps_rem_worst=av.eps(remw),
                              eps_del_max=av.eps(max(dels)), eps_del_worst=av.eps(max(delw))))
            log(f"  stage5 eps={eps:g} {lab}: cum churn {cum:.3f}, eps rem {av.eps(rem):.2f} (worst {av.eps(remw):.2f}), "
                f"eps del {av.eps(max(dels)):.2f} (worst {av.eps(max(delw)):.2f})")


# ------------------------------------------------------------------ Stage 6: frontier seeds 2-3 (block 2 design)
def stage6(D, rows):
    spec = mr.Spec(D["sizes"])
    cnt = spec.counts(D["X"])
    key = deletion.RowKey(D["sizes"])
    X, n, d = D["X"], D["n"], D["d"]
    lams = [0.1, 0.25, LSTAR, 0.5, 1.0]
    for eps in EPS:
        sg = mr.sigmas(eps, d)
        for seed in FLAGS["s6_seeds"]:
            b = [70, seed, int(eps)]
            st, s0, bf = b2.release(spec, cnt, sg, n, b + [0], b + [1])
            rid0 = f"s6_adult_e{eps:g}_s{seed}_base"
            CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0)
            for t in range(FLAGS["s6_trials"]):
                xi = int(np.random.default_rng(b + [2, t]).integers(n))
                x = X[xi]
                regen = None
                for lab, kind, lam, li in [("REGEN", "REGEN", 1.0, 0)] + [(f"OURS-{l:.3g}", "OURS", l, i + 1) for i, l in enumerate(lams)]:
                    reuse = (regen["meas"], regen["model"]) if (kind == "OURS" and lam == 1.0) else None
                    sm = b + [4, t, 0] if (kind == "REGEN" or lam == 1.0) else b + [4, t, li]
                    new, info = b2.delete(spec, st, x[None], kind, sg, lam, sm, b + [5, t, li], reuse=reuse)
                    if kind == "REGEN":
                        regen = new
                    CACHE.put(f"{rid0}_t{t}_{lab}", new, kind="fresh" if kind == "REGEN" else "coupled", seed_samp=b + [5, t, li],
                              state_samp=info["rng_state_samp"], parent=rid0, deleted=[xi], extra=dict(lam=lam))
                    cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                    rd, rr, wd, wr = mst_acct(kind, lam, info["edges_shared"], sg["rho"], d)
                    rows.append(dict(eps=eps, seed=seed, trial=t, method=lab, lam=lam, churn_multiset=cm,
                                     edges_shared=info["edges_shared"], frac_edges_shared=info["edges_shared"] / (d - 1),
                                     fit_sec=info["fit_sec"], rho=sg["rho"], source="block3", **adict(rd, rr, wd, wr, sg["rho"])))
            log(f"  stage6 eps={eps:g} seed={seed} done")


# ------------------------------------------------------------------ main
def main():
    log(f"priority {PRIORITY}; python {sys.version.split()[0]}; smoke={SMOKE}; PGM {mr.PGM_COMMIT[:10]}; real MST "
        f"{b2.ENGINE}-{b2.ITERS}; lambda* MST {LSTAR:.6f}; lambda*_PB {LSTAR_PB:.6f}")
    DATA = {nm: data.load(nm) for nm in ["adult", "bank-marketing", "mushroom"]}
    for nm in DATA:
        DATA[nm]["name"] = nm
    DATA["electricity"] = b2.load_b2()
    DATA["census-income"] = b1.load_large()
    run_tests("start")
    M = DATA["mushroom"]
    spec = mr.Spec(M["sizes"]); sg = mr.sigmas(1.0, spec.d)
    meas = mr.measure_fresh(spec, spec.counts(M["X"]), sg, np.random.default_rng(999))
    t = time.time(); b2.fit(spec, meas, sg); FIT["mushroom"] = time.time() - t
    STATE["mushroom_fit_probe_sec"] = FIT["mushroom"]
    log(f"Step 0b probe: one {b2.ENGINE}-{b2.ITERS} real-MST fit on mushroom = {FIT['mushroom']:.2f}s (n={M['n']}, d={M['d']})")
    for nm, fn, func, args in (("stage1", "pb_trials.csv", stage1, (DATA,)),):
        t = time.time(); rows = []; func(*args, rows); save(rows, fn); SEC[nm] = time.time() - t
    STATE["s1_done"] = True
    t = time.time(); rows = []; stage2(DATA["mushroom"], rows); save(rows, "mushroom_mst.csv"); SEC["stage2"] = time.time() - t
    STATE["s2_done"] = True
    apply_ladder("after Stage 2")
    t = time.time(); rows, tr = [], []; stage3(DATA["adult"], rows, tr); save(rows, "t6_targets.csv"); save(tr, "t6_trials.csv")
    SEC["stage3"] = time.time() - t
    t = time.time(); rows = []; stage4(DATA, rows); save(rows, "main10_new_trials.csv"); SEC["stage4"] = time.time() - t
    t = time.time(); rows, sr = [], []; stage5(DATA["adult"], rows, sr); save(rows, "stream_updates.csv"); save(sr, "stream.csv")
    SEC["stage5"] = time.time() - t
    if FLAGS["s6"]:
        t = time.time(); rows = []; stage6(DATA["adult"], rows); save(rows, "frontier_new.csv"); SEC["stage6"] = time.time() - t
    run_tests("end")
    total = (time.time() - T0) / 60
    meta = dict(command="python experiments/run_campaign_b3.py", interpreter=sys.executable, python=sys.version.split()[0],
                priority=PRIORITY, smoke=SMOKE, total_min=total, stage_min={k: v / 60 for k, v in SEC.items()},
                reductions=REDUCTIONS, tests=TESTS, flags=FLAGS, lambda_star=LSTAR, lambda_star_pb=LSTAR_PB,
                pgm_commit=mr.PGM_COMMIT, engine=b2.ENGINE, iters=b2.ITERS,
                state={k: v for k, v in STATE.items() if isinstance(v, (int, float))})
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=2, default=str)
    log(f"ALL DONE in {total:.2f} min")


if __name__ == "__main__":
    main()
