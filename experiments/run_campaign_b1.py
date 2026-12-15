"""dpdel campaign block 1 -- python experiments/run_campaign_b1.py  (outputs -> results/campaign_b1)
Order: hashes (done before) -> split check -> tests -> census timing probe -> Stage 1 (forecast) -> Stage 2
(forecast after first trial) -> Stage 3."""
import os
import sys

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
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
from dpdel import attacks, b1, data, deletion, metrics, synth  # noqa: E402
from dpdel import mst_real as mr  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.environ.get("DPDEL_OUT") or os.path.join(ROOT, "results", "campaign_b1")
os.makedirs(OUT, exist_ok=True)
CACHE = b1.Cache(os.path.join(OUT, "cache"))
SMOKE = os.environ.get("DPDEL_SMOKE") == "1"
TARGET, CAP = 75.0, 90.0
EPS = [1.0, 4.0]
FLAGS = dict(s1_seeds=list(range(10)), s1_trials=8, s1_k=10, n_decoys=20, s2_seeds=[0, 1, 2, 3, 4], s2_trials=4,
             s2_ours05=True, s3_eps=[1.0, 4.0], s3_seeds=[0, 1, 2], s3_trials=3, iters=300, iters_hi=1000,
             iters_ref=4000)
if SMOKE:
    FLAGS.update(s1_seeds=[0, 1], s1_trials=2, s2_seeds=[0], s2_trials=1, s3_seeds=[0], s3_trials=1,
                 iters=20, iters_hi=40, iters_ref=80)
mr.ITERS = FLAGS["iters"]
REDUCTIONS, TESTS, SEC, NOTES = [], [], {}, {}
T0 = time.time()
STATE = {}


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


def drop_rows(S_old, S_new, rep, key):
    return S_old[rep] if rep is not None else deletion.ms_difference_rows(S_old, S_new, key)


# ------------------------------------------------------------------ forecast / ladder
def forecast():
    f300 = STATE["adult_fit"]
    fc = STATE["census_fit"]
    done = STATE.get("s1_seeds_done", 0)
    per_seed = STATE["s1_first_seed"] * (1 + 2 * FLAGS["s1_trials"]) / (1 + 2 * STATE["s1_first_trials"])
    s1 = 0 if STATE.get("s1_done") else (4 * len(FLAGS["s1_seeds"]) - done) * per_seed * 1.05
    nfit = 3 if FLAGS["s2_ours05"] else 2
    s2_seed = fc + FLAGS["s2_trials"] * (nfit * fc + STATE["census_trial_overhead"] * (nfit + 1) / 4)
    s2_left = len(EPS) * len(FLAGS["s2_seeds"]) - STATE.get("s2_seeds_done", 0)
    s2 = 0 if STATE.get("s2_done") else s2_left * s2_seed
    s3_seed = (1 + FLAGS["s3_trials"]) * f300 * (1 + FLAGS["iters_hi"] / FLAGS["iters"]) + f300 * FLAGS["iters_ref"] / FLAGS["iters"] \
        + 4 * FLAGS["s3_trials"] * 1.5
    s3 = len(FLAGS["s3_eps"]) * len(FLAGS["s3_seeds"]) * s3_seed
    return (time.time() - T0 + s1 + s2 + s3 + 120) / 60


LADDER = [("1: Stage 1 with 6 trials per seed", lambda: FLAGS.update(s1_trials=6), "s1"),
          ("2: Stage 2 without OURS-0.5", lambda: FLAGS.update(s2_ours05=False), "s2"),
          ("3: Stage 2 with seeds 0-2", lambda: FLAGS.update(s2_seeds=[0, 1, 2]), "s2"),
          ("4: Stage 3 at eps = 4 only", lambda: FLAGS.update(s3_eps=[4.0]), "s3")]


def apply_ladder(where):
    fc = forecast()
    log(f"FORECAST ({where}) total = {fc:.1f} min (target {TARGET}, cap {CAP})")
    for lab, fn, stage in LADDER:
        if fc <= TARGET:
            break
        if lab in [r.split(" (")[0] for r in REDUCTIONS]:
            continue
        if stage == "s1" and STATE.get("s1_done"):
            continue
        fn()
        REDUCTIONS.append(f"{lab} (forecast {fc:.1f} min, at {where})")
        fc = forecast()
        log(f"REDUCTION {lab} -> forecast {fc:.1f} min")
    return fc


# ------------------------------------------------------------------ Stage 1
def stage1(DATA, trows, prows):
    M = [("REGEN", "REGEN", 1.0), ("OURS-1", "OURS", 1.0), ("OURS-0.5", "OURS", 0.5)]
    for di, ds in enumerate(["adult", "bank-marketing"]):
        D = DATA[ds]
        spec = mr.Spec(D["sizes"])
        cnt = spec.counts(D["X"])
        key = deletion.RowKey(D["sizes"])
        X, Xt, n, d = D["X"], D["Xtest"], D["n"], D["d"]
        for eps in EPS:
            sg = mr.sigmas(eps, d)
            for seed in FLAGS["s1_seeds"]:
                ts = time.time()
                b = [10, seed, di, int(eps)]
                t0 = time.time()
                st, s0 = b1.release(spec, cnt, sg, n, b + [0], b + [1])
                base_fit = time.time() - t0
                rid0 = f"s1_{ds}_e{eps:g}_s{seed}_base"
                CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0,
                          extra=dict(seed_meas=b + [0], iters=mr.ITERS))
                freqs = attacks.marg_freqs(st["S"], D["sizes"])
                edges_old = list(st["meas"]["edges"])
                ntr = FLAGS["s1_trials"]
                for t in range(ntr):
                    B = np.random.default_rng(b + [2, t]).choice(n, FLAGS["s1_k"], replace=False)
                    dec = b1.exch_decoys(np.random.default_rng(b + [3, t]), Xt.shape[0], FLAGS["n_decoys"])
                    C = np.vstack([X[B], Xt[dec]])
                    k = len(B)
                    regen = None
                    for mi, (lab, kind, lam) in enumerate(M):
                        sm = b + [4, t, 0] if lab in ("REGEN", "OURS-1") else b + [4, t, mi]
                        ss = b + [5, t, mi]
                        reuse = (regen["meas"], regen["model"]) if lab == "OURS-1" else None
                        new, info = b1.delete_batch(spec, st, X[B], kind, sg, lam, sm, ss, reuse=reuse)
                        if lab == "REGEN":
                            regen = new
                        rid = f"{rid0}_t{t}_{lab}"
                        CACHE.put(rid, new, kind="fresh" if kind == "REGEN" else "coupled", seed_samp=ss,
                                  state_samp=info["rng_state_samp"], parent=rid0, deleted=B, decoys=dec,
                                  extra=dict(seed_meas=sm, lam=lam, method=lab, shares_fit_with="REGEN" if reuse else None))
                        rep = info["replaced"]
                        cm, R = deletion.churn_and_removed(st["S"], new["S"], rep, key)
                        drop = drop_rows(st["S"], new["S"], rep, key)
                        s1_, s2_ = attacks.scores(R, freqs, C)
                        p1, p2 = b1.pick_rates(s1_, k), b1.pick_rates(s2_, k)
                        pd_ = b1.pick_rates(b1.adrop_prior_scores(spec, drop, st["S"], edges_old, C), k)
                        ps_ = b1.pick_rates(b1.adrop_scores(spec, drop, st["S"], edges_old, C), k)
                        rd, rr = av.rho_two(kind, lam, info["edges_shared"], sg["rho"], d)
                        cr, cg = b1.ceil_rigorous(rd), b1.ceil_gauss(rd)
                        for i in range(k):
                            prows.append(dict(dataset=ds, eps=eps, seed=seed, trial=t, method=lab, target=int(B[i]),
                                              pick_syn1=p1[i], pick_syn2=p2[i], pick_adrop=pd_[i], pick_adrop_spec=ps_[i],
                                              ceil_rigorous=cr, ceil_gauss=cg, rho_del=rd))
                        trows.append(dict(dataset=ds, eps=eps, seed=seed, trial=t, method=lab, k=k, churn_multiset=cm,
                                          n_dropped=int(drop.shape[0]), edges_shared=info["edges_shared"],
                                          frac_edges_shared=info["edges_shared"] / (d - 1),
                                          tree_changed=bool(info["tree_changed"]), rho=sg["rho"], rho_del=rd,
                                          rho_rem=rr, eps_del=av.eps(rd), eps_rem=av.eps(rr), fit_sec=info["fit_sec"],
                                          base_fit_sec=base_fit, update_sec=info["sec"]))
                sec = time.time() - ts
                STATE["s1_seeds_done"] = STATE.get("s1_seeds_done", 0) + 1
                log(f"  stage1 {ds} eps={eps:g} seed={seed}: {sec:.0f}s ({ntr} trials)")
                if "s1_first_seed" not in STATE:
                    STATE.update(s1_first_seed=sec, s1_first_trials=ntr, adult_fit=base_fit)
                    apply_ladder("after Stage 1 first seed")
            save(prows, "rows_targets.csv")
            save(trows, "rows_trials.csv")


# ------------------------------------------------------------------ Stage 2: census on real MST
def stage2(L, rows):
    spec = mr.Spec(L["sizes"])
    cnt = spec.counts(L["X"])
    key = deletion.RowKey(L["sizes"])
    dom = synth.Domain(L["sizes"])
    pc = synth.pair_counts(L["X"], dom)
    X, Xt, n, d = L["X"], L["Xtest"], L["n"], L["d"]
    first = True
    for eps in EPS:
        sg = mr.sigmas(eps, d)
        for seed in list(FLAGS["s2_seeds"]):
            if seed not in FLAGS["s2_seeds"]:
                continue
            b = [20, seed, int(eps)]
            t0 = time.time()
            st, s0 = b1.release(spec, cnt, sg, n, b + [0], b + [1])
            base_fit = time.time() - t0
            rid0 = f"s2_census_e{eps:g}_s{seed}_base"
            CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0, extra=dict(seed_meas=b + [0], iters=mr.ITERS))
            freqs = attacks.marg_freqs(st["S"], L["sizes"])
            for t in range(FLAGS["s2_trials"]):
                tt = time.time()
                xi = int(np.random.default_rng(b + [2, t]).integers(n))
                x = X[xi]
                dec = b1.exch_decoys(np.random.default_rng(b + [3, t]), Xt.shape[0], FLAGS["n_decoys"])
                C = np.vstack([x[None], Xt[dec]])
                c_mx = spec.sub(cnt, x[None])
                c_real2 = synth.remove_record(pc, x, dom)
                M = [("REGEN", "REGEN", 1.0), ("OURS-1", "OURS", 1.0), ("SUBTRACT", "SUBTRACT", 0.0)]
                if FLAGS["s2_ours05"]:
                    M.append(("OURS-0.5", "OURS", 0.5))
                regen = None
                for mi, (lab, kind, lam) in enumerate(M):
                    sm = b + [4, t, 0] if lab in ("REGEN", "OURS-1") else b + [4, t, mi]
                    ss = b + [5, t, mi]
                    reuse = (regen["meas"], regen["model"]) if lab == "OURS-1" else None
                    new, info = b1.delete_batch(spec, st, x[None], kind, sg, lam, sm, ss, reuse=reuse)
                    if lab == "REGEN":
                        regen = new
                    rid = f"{rid0}_t{t}_{lab}"
                    CACHE.put(rid, new, kind="fresh" if kind == "REGEN" else "coupled", seed_samp=ss,
                              state_samp=info["rng_state_samp"], parent=rid0, deleted=[xi], decoys=dec,
                              extra=dict(seed_meas=sm, lam=lam, method=lab))
                    cm, R = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                    s1_, s2_ = attacks.scores(R, freqs, C)
                    sw = mr.amarg_w(spec, st["meas"], new["meas"], c_mx, c_mx, C, sg, kind, lam)
                    rd, rr = av.rho_two(kind, lam, info["edges_shared"], sg["rho"], d)
                    r = dict(dataset="census-income", eps=eps, seed=seed, trial=t, method=lab, churn_multiset=cm,
                             pick_syn1=b1.pick_rates(s1_, 1)[0], pick_syn2=b1.pick_rates(s2_, 1)[0],
                             pick_marg_w=b1.pick_rates(sw, 1)[0], ceil_rigorous=b1.ceil_rigorous(rd),
                             ceil_gauss=b1.ceil_gauss(rd), rho_del=rd, rho_rem=rr, edges_shared=info["edges_shared"],
                             frac_edges_shared=info["edges_shared"] / (d - 1), fit_sec=info["fit_sec"],
                             base_fit_sec=base_fit, update_sec=info["sec"], marg_tv=np.nan, tstr_acc=np.nan)
                    if lab != "SUBTRACT":
                        r["marg_tv"] = metrics.pairwise_tv(new["S"], c_real2, dom)
                        r["tstr_acc"] = metrics.tstr(new["S"], Xt, L["sizes"], L["target"])
                    rows.append(r)
                log(f"  stage2 census eps={eps:g} seed={seed} trial={t}: {time.time() - tt:.0f}s")
                if first:
                    first = False
                    fits = sum(rr_["fit_sec"] for rr_ in rows)
                    STATE["census_fit"] = base_fit
                    STATE["census_trial_overhead"] = max(0.0, (time.time() - tt) - fits) * 4 / len(M)
                    apply_ladder("after Stage 2 first trial")
            STATE["s2_seeds_done"] = STATE.get("s2_seeds_done", 0) + 1
            save(rows, "census.csv")


# ------------------------------------------------------------------ Stage 3: iterations ablation
def stage3(D, rows):
    spec = mr.Spec(D["sizes"])
    cnt = spec.counts(D["X"])
    key = deletion.RowKey(D["sizes"])
    dom = synth.Domain(D["sizes"])
    pc = synth.pair_counts(D["X"], dom)
    X, n, d = D["X"], D["n"], D["d"]
    for eps in FLAGS["s3_eps"]:
        sg = mr.sigmas(eps, d)
        for seed in FLAGS["s3_seeds"]:
            b = [30, seed, int(eps)]
            ref = None
            for it in (FLAGS["iters"], FLAGS["iters_hi"]):
                t0 = time.time()
                st, s0 = b1.release(spec, cnt, sg, n, b + [0], b + [1], iters=it)
                bf = time.time() - t0
                rid0 = f"s3_adult_e{eps:g}_s{seed}_it{it}_base"
                CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0, extra=dict(seed_meas=b + [0], iters=it))
                if ref is None:
                    t1 = time.time()
                    ref = mr.fit(spec, st["meas"], sg, iters=FLAGS["iters_ref"])
                    rows.append(dict(kind="reference", eps=eps, seed=seed, iters=FLAGS["iters_ref"],
                                     fit_sec=time.time() - t1))
                rows.append(dict(kind="clique_tv", eps=eps, seed=seed, iters=it, max_clique_tv=b1.max_clique_tv(st["model"], ref),
                                 fit_sec=bf))
                for t in range(FLAGS["s3_trials"]):
                    xi = int(np.random.default_rng(b + [2, t]).integers(n))
                    x = X[xi]
                    c_real2 = synth.remove_record(pc, x, dom)
                    regen = None
                    for mi, (lab, kind) in enumerate((("REGEN", "REGEN"), ("OURS-1", "OURS"))):
                        reuse = (regen["meas"], regen["model"]) if lab == "OURS-1" else None
                        new, info = b1.delete_batch(spec, st, x[None], kind, sg, 1.0, b + [4, t, 0], b + [5, t, mi],
                                                    reuse=reuse, iters=it)
                        if lab == "REGEN":
                            regen = new
                        cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                        rows.append(dict(kind="update", eps=eps, seed=seed, iters=it, trial=t, method=lab,
                                         churn_multiset=cm, tstr_acc=metrics.tstr(new["S"], D["Xtest"], D["sizes"], D["target"]),
                                         marg_tv=metrics.pairwise_tv(new["S"], c_real2, dom),
                                         edges_shared=info["edges_shared"], fit_sec=info["fit_sec"]))
            log(f"  stage3 eps={eps:g} seed={seed} done")
            save(rows, "iters.csv")


# ------------------------------------------------------------------ main
def main():
    log(f"priority {PRIORITY}; python {sys.version.split()[0]}; smoke={SMOKE}; PGM {mr.PGM_COMMIT[:10]}; iters {mr.ITERS}")
    DATA = {nm: data.load(nm) for nm in ["adult", "bank-marketing"]}
    L = b1.load_large()
    split = []
    for D in (DATA["adult"], DATA["bank-marketing"], L):
        split += b1.split_check(D)
    save(split, "split_check.csv")
    pmin = min(r["chi2_p"] for r in split)
    log(f"split check: min chi2 p = {pmin:.4f} over {len(split)} attributes; any < 0.001: {pmin < 0.001}")
    if pmin < 0.001:
        raise SystemExit("STOP: train/holdout split check failed (p < 0.001)")
    run_tests("start")
    # census timing probe (for the forecast)
    t = time.time()
    spec = mr.Spec(L["sizes"])
    sgp = mr.sigmas(1.0, spec.d)
    mp = mr.measure_fresh(spec, spec.counts(L["X"]), sgp, np.random.default_rng(999))
    t1 = time.time(); mr.fit(spec, mp, sgp); STATE["census_fit"] = time.time() - t1
    STATE["census_trial_overhead"] = 25.0
    SEC["census_probe"] = time.time() - t
    log(f"census timing probe: one {mr.ITERS}-iteration fit {STATE['census_fit']:.1f}s")

    t = time.time(); trows, prows = [], []
    stage1(DATA, trows, prows)
    STATE["s1_done"] = True
    SEC["stage1"] = time.time() - t
    t = time.time(); rows2 = []
    stage2(L, rows2)
    STATE["s2_done"] = True
    SEC["stage2"] = time.time() - t
    t = time.time(); rows3 = []
    stage3(DATA["adult"], rows3)
    SEC["stage3"] = time.time() - t
    run_tests("end")
    total = (time.time() - T0) / 60
    meta = dict(command="python experiments/run_campaign_b1.py", interpreter=sys.executable,
                python=sys.version.split()[0], priority=PRIORITY, smoke=SMOKE, total_min=total,
                stage_min={k: v / 60 for k, v in SEC.items()}, reductions=REDUCTIONS, tests=TESTS, flags=FLAGS,
                pgm_commit=mr.PGM_COMMIT, census=dict(n=L["n"], d=L["d"], dropped=L["dropped"]),
                split_min_p=pmin, state={k: v for k, v in STATE.items() if not isinstance(v, (list, dict))})
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=2, default=str)
    log(f"ALL DONE in {total:.2f} min")


if __name__ == "__main__":
    main()
