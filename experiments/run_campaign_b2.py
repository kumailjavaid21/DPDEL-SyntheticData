"""dpdel campaign block 2 -- python experiments/run_campaign_b2.py  (outputs -> results/campaign_b2)
Order: (hashes, engine check, download done before) -> split check -> tests -> Stage 3 -> Stage 1 (forecast)
-> Stage 2 (forecast after first cell) -> Stage 4."""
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
from dpdel import b1, b2, data, deletion, metrics, synth  # noqa: E402
from dpdel import mst_real as mr  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.environ.get("DPDEL_OUT") or os.path.join(ROOT, "results", "campaign_b2")
os.makedirs(OUT, exist_ok=True)
CACHE = b1.Cache(os.path.join(OUT, "cache"))
SMOKE = os.environ.get("DPDEL_SMOKE") == "1"
TARGET, CAP = 75.0, 90.0
EPS = [1.0, 4.0]
LSTAR = float(av.lambda_star_persist())
DEC = json.load(open(os.path.join(ROOT, "results", "campaign_b2", "engine_decision.json")))
FLAGS = dict(engine=DEC["adopted"], iters=1000, s1_eps=[1.0, 4.0], s1_seeds=[0, 1], s1_trials=2, s1_iters=4000,
             s2_seeds=[0, 1, 2, 3, 4], s2_trials={"adult": 2, "bank-marketing": 2, "new": 2, "census-income": 1},
             s3_seeds=list(range(10)), s3_trials=100, n_decoys=20, s4_eps=[1.0, 4.0], s4_seeds=[0, 1], s4_trials=2,
             s4_lams=[0.1, 0.25, LSTAR, 0.5, 1.0])
if SMOKE:
    FLAGS.update(iters=20, s1_seeds=[0], s1_trials=1, s1_iters=40, s2_seeds=[0],
                 s2_trials={"adult": 1, "bank-marketing": 1, "new": 1, "census-income": 1}, s3_seeds=[0, 1], s3_trials=3,
                 s4_seeds=[0], s4_trials=1)
b2.ENGINE, b2.ITERS = FLAGS["engine"], FLAGS["iters"]
REDUCTIONS, TESTS, SEC, NOTES, STATE = [], [], {}, {}, {}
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


def acct(kind, lam, sh, rho, d):
    rd, rr = av.rho_two(kind, lam, sh, rho, d)
    wd, wr = av.rho_two_worst(kind, lam, rho, d)
    return dict(rho_del=rd, rho_rem=rr, rho_del_worst=wd, rho_rem_worst=wr, rho_del_u=rd / rho, rho_rem_u=rr / rho,
                rho_del_worst_u=wd / rho, rho_rem_worst_u=wr / rho, eps_del=av.eps(rd), eps_rem=av.eps(rr),
                eps_del_worst=av.eps(wd), eps_rem_worst=av.eps(wr))


# ------------------------------------------------------------------ forecast / ladder
def fit_time(ds):
    f = STATE["fit1000_adult"]
    return f * {"adult": 1.0, "bank-marketing": 1.15, "new": 0.6, "census-income": 2.6}[ds]


def forecast():
    over = {"adult": 3.0, "bank-marketing": 3.0, "new": 2.5, "census-income": 12.0}
    s2 = 0.0
    for ds in ("adult", "bank-marketing", "new", "census-income"):
        for e in EPS:
            if (ds, e) in STATE.get("s2_cells_done", set()):
                continue
            tr = FLAGS["s2_trials"][ds]
            s2 += len(FLAGS["s2_seeds"]) * (fit_time(ds) * (1 + tr) + tr * over[ds])
    nl = len([l for l in FLAGS["s4_lams"] if l != 1.0])
    s4 = len(FLAGS["s4_eps"]) * len(FLAGS["s4_seeds"]) * (fit_time("adult") * (1 + FLAGS["s4_trials"] * (1 + nl))
                                                          + FLAGS["s4_trials"] * 5 * 1.5)
    return (time.time() - T0 + s2 + s4 + 60) / 60


LADDER = [("1: Stage 4 at eps = 4 only", lambda: FLAGS.update(s4_eps=[4.0]), None),
          ("2: Stage 1 at eps = 1 only", None, "Stage 1 already complete when the first forecast is taken"),
          ("3: Stage 2 new dataset with 1 trial per seed", lambda: FLAGS["s2_trials"].update(new=1), None),
          ("4: Stage 2 adult and bank with 1 trial per seed",
           lambda: FLAGS["s2_trials"].update(**{"adult": 1, "bank-marketing": 1}), None)]


def apply_ladder(where):
    fc = forecast()
    log(f"FORECAST ({where}) total = {fc:.1f} min (target {TARGET}, cap {CAP})")
    for lab, fn, why in LADDER:
        if fc <= TARGET:
            break
        if any(r.startswith(lab) for r in REDUCTIONS):
            continue
        if fn is None:
            REDUCTIONS.append(f"{lab}: not applicable ({why})")
            log(f"REDUCTION {lab}: not applicable")
            continue
        fn()
        REDUCTIONS.append(f"{lab} (forecast {fc:.1f} min, at {where})")
        fc = forecast()
        log(f"REDUCTION {lab} -> forecast {fc:.1f} min")


# ------------------------------------------------------------------ Stage 3: table attacks on the new dataset
def stage3(D, rows):
    spec = mr.Spec(D["sizes"])
    cnt = spec.counts(D["X"])
    X, Xt, n, d = D["X"], D["Xtest"], D["n"], D["d"]
    M = [("REGEN", "REGEN", 1.0), ("SUBTRACT", "SUBTRACT", 0.0), ("OURS-1", "OURS", 1.0), ("OURS-0.5", "OURS", 0.5),
         ("OURS-lam*", "OURS", LSTAR)]
    for eps in EPS:
        sg = mr.sigmas(eps, d)
        for seed in FLAGS["s3_seeds"]:
            for t in range(FLAGS["s3_trials"]):
                b = [60, seed, int(eps), t]
                old = mr.measure_fresh(spec, cnt, sg, np.random.default_rng(b + [0]))
                ix, ir = np.random.default_rng(b + [1]).choice(n, 2, replace=False)
                x, r = X[ix], X[ir]
                dec = b1.exch_decoys(np.random.default_rng(b + [2]), Xt.shape[0], FLAGS["n_decoys"])
                c_mx, c_mr = spec.sub(cnt, x[None]), spec.sub(cnt, r[None])
                c2_mr = spec.sub(c_mx, r[None])
                Cx, Cr = np.vstack([x[None], Xt[dec]]), np.vstack([r[None], Xt[dec]])
                for mi, (lab, kind, lam) in enumerate(M):
                    rng = np.random.default_rng(b + [3, mi])
                    new = mr.measure_fresh(spec, c_mx, sg, rng) if kind == "REGEN" else \
                        (mr.measure_subtract(spec, old, x[None]) if kind == "SUBTRACT" else
                         mr.measure_ours(spec, c_mx, old, sg, lam, rng))
                    sw = mr.amarg_w(spec, old, new, c_mx, c_mx, Cx, sg, kind, lam)
                    s1, s2 = mr.arem(spec, old, new, c_mr, c2_mr, Cr, sg, kind, lam)
                    sh = len(set(old["edges"]) & set(new["edges"]))
                    a = acct(kind, lam, sh, sg["rho"], d)
                    rows.append(dict(dataset=D["name"], eps=eps, seed=seed, trial=t, method=lab, lam=lam, edges_shared=sh,
                                     frac_edges_shared=sh / (d - 1), pick_marg_w=b1.pick_rates(sw, 1)[0],
                                     pick_rem1=b1.pick_rates(s1, 1)[0], pick_rem2=b1.pick_rates(s2, 1)[0],
                                     ceil_marg_w_rig=b1.ceil_rigorous(a["rho_del"]), ceil_marg_w_gauss=b1.ceil_gauss(a["rho_del"]),
                                     ceil_rem1_rig=b1.ceil_rigorous(sg["rho"]), ceil_rem1_gauss=b1.ceil_gauss(sg["rho"]),
                                     ceil_rem2_rig=b1.ceil_rigorous(a["rho_rem"]), ceil_rem2_gauss=b1.ceil_gauss(a["rho_rem"]),
                                     rho=sg["rho"], **a))
            log(f"  stage3 {D['name']} eps={eps:g} seed={seed} done")


# ------------------------------------------------------------------ Stage 1: convergence check (MD-4000)
def stage1(D, rows):
    spec = mr.Spec(D["sizes"])
    cnt = spec.counts(D["X"])
    key = deletion.RowKey(D["sizes"])
    dom = synth.Domain(D["sizes"])
    pc = synth.pair_counts(D["X"], dom)
    X, n = D["X"], D["n"]
    for eps in FLAGS["s1_eps"]:
        sg = mr.sigmas(eps, spec.d)
        for seed in FLAGS["s1_seeds"]:
            b = [30, seed, int(eps)]  # identical seeding to block 1 Stage 3 -> identical measurements
            for setting, eng, it in (("MD-4000", "MD", FLAGS["s1_iters"]), (f"{FLAGS['engine']}-1000 (extra)", FLAGS["engine"], FLAGS["iters"])):
                b2.ENGINE = eng
                st, s0, bf = b2.release(spec, cnt, sg, n, b + [0], b + [1], iters=it)
                rid0 = f"s1_adult_e{eps:g}_s{seed}_{eng}{it}_base"
                CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0, extra=dict(seed_meas=b + [0], iters=it, engine=eng))
                for t in range(FLAGS["s1_trials"]):
                    xi = int(np.random.default_rng(b + [2, t]).integers(n))
                    x = X[xi]
                    c_real2 = synth.remove_record(pc, x, dom)
                    regen = None
                    for mi, lab in enumerate(("REGEN", "OURS-1")):
                        reuse = (regen["meas"], regen["model"]) if lab == "OURS-1" else None
                        new, info = b2.delete(spec, st, x[None], "REGEN" if lab == "REGEN" else "OURS", sg, 1.0,
                                              b + [4, t, 0], b + [5, t, mi], reuse=reuse, iters=it)
                        if lab == "REGEN":
                            regen = new
                        CACHE.put(f"{rid0}_t{t}_{lab}", new, kind="fresh" if lab == "REGEN" else "coupled", seed_samp=b + [5, t, mi],
                                  state_samp=info["rng_state_samp"], parent=rid0, deleted=[xi], extra=dict(engine=eng, iters=it))
                        cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                        rows.append(dict(setting=setting, engine=eng, iters=it, eps=eps, seed=seed, trial=t, method=lab,
                                         churn_multiset=cm, tstr_acc=metrics.tstr(new["S"], D["Xtest"], D["sizes"], D["target"]),
                                         marg_tv=metrics.pairwise_tv(new["S"], c_real2, dom), fit_sec=info["fit_sec"],
                                         base_fit_sec=bf, couple_sec=info["couple_sec"], edges_shared=info["edges_shared"]))
                if eng == "MD":
                    STATE["fit4000"] = bf
                else:
                    STATE["fit1000_adult"] = bf
            log(f"  stage1 eps={eps:g} seed={seed} done")
    b2.ENGINE = FLAGS["engine"]


# ------------------------------------------------------------------ Stage 2: main table
def stage2(DATA, rows, real_rows):
    for di, ds in enumerate(("adult", "bank-marketing", "new", "census-income")):
        D = DATA[ds]
        spec = mr.Spec(D["sizes"])
        cnt = spec.counts(D["X"])
        key = deletion.RowKey(D["sizes"])
        dom = synth.Domain(D["sizes"])
        pc = synth.pair_counts(D["X"], dom)
        X, Xt, n, d = D["X"], D["Xtest"], D["n"], D["d"]
        rt, maj = b2.real_tstr(D)
        real_rows.append(dict(dataset=D["name"], real_tstr=rt, majority_rate=maj, n=n, d=d))
        for eps in EPS:
            sg = mr.sigmas(eps, d)
            tc = time.time()
            for seed in FLAGS["s2_seeds"]:
                b = [50, di, seed, int(eps)]
                st, s0, bf = b2.release(spec, cnt, sg, n, b + [0], b + [1])
                rid0 = f"s2_{D['name']}_e{eps:g}_s{seed}_base"
                CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0, extra=dict(seed_meas=b + [0], iters=b2.ITERS, engine=b2.ENGINE))
                for t in range(FLAGS["s2_trials"][ds]):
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
                                  state_samp=info["rng_state_samp"], parent=rid0, deleted=[xi], extra=dict(engine=b2.ENGINE, iters=b2.ITERS))
                        cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                        rows.append(dict(dataset=D["name"], eps=eps, seed=seed, trial=t, method=lab, n=n, d=d, churn_multiset=cm,
                                         churn_aligned=float(np.mean(np.any(new["S"] != st["S"], axis=1))),
                                         edges_shared=info["edges_shared"], frac_edges_shared=info["edges_shared"] / (d - 1),
                                         tstr_acc=metrics.tstr(new["S"], Xt, D["sizes"], D["target"]),
                                         marg_tv=metrics.pairwise_tv(new["S"], c_real2, dom), fit_sec=info["fit_sec"],
                                         base_fit_sec=bf, couple_sec=info["couple_sec"]))
            STATE.setdefault("s2_cells_done", set()).add((ds, eps))
            log(f"  stage2 {D['name']} eps={eps:g}: {time.time() - tc:.0f}s ({FLAGS['s2_trials'][ds]} trials/seed)")
            save(rows, "main_table.csv")
            if not STATE.get("s2_first"):
                STATE["s2_first"] = True
                apply_ladder("after Stage 2 first cell")


# ------------------------------------------------------------------ Stage 4: lambda frontier
def stage4(D, rows):
    spec = mr.Spec(D["sizes"])
    cnt = spec.counts(D["X"])
    key = deletion.RowKey(D["sizes"])
    X, n, d = D["X"], D["n"], D["d"]
    for eps in FLAGS["s4_eps"]:
        sg = mr.sigmas(eps, d)
        for seed in FLAGS["s4_seeds"]:
            b = [70, seed, int(eps)]
            st, s0, bf = b2.release(spec, cnt, sg, n, b + [0], b + [1])
            rid0 = f"s4_adult_e{eps:g}_s{seed}_base"
            CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0, extra=dict(seed_meas=b + [0]))
            for t in range(FLAGS["s4_trials"]):
                xi = int(np.random.default_rng(b + [2, t]).integers(n))
                x = X[xi]
                regen = None
                for lab, kind, lam, li in [("REGEN", "REGEN", 1.0, 0)] + [(f"OURS-{l:.3g}", "OURS", l, i + 1)
                                                                          for i, l in enumerate(FLAGS["s4_lams"])]:
                    reuse = (regen["meas"], regen["model"]) if (kind == "OURS" and lam == 1.0) else None
                    sm = b + [4, t, 0] if (kind == "REGEN" or lam == 1.0) else b + [4, t, li]
                    new, info = b2.delete(spec, st, x[None], kind, sg, lam, sm, b + [5, t, li], reuse=reuse)
                    if kind == "REGEN":
                        regen = new
                    CACHE.put(f"{rid0}_t{t}_{lab}", new, kind="fresh" if kind == "REGEN" else "coupled", seed_samp=b + [5, t, li],
                              state_samp=info["rng_state_samp"], parent=rid0, deleted=[xi], extra=dict(lam=lam))
                    cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                    rows.append(dict(eps=eps, seed=seed, trial=t, method=lab, lam=lam, churn_multiset=cm,
                                     edges_shared=info["edges_shared"], frac_edges_shared=info["edges_shared"] / (d - 1),
                                     fit_sec=info["fit_sec"], rho=sg["rho"], **acct(kind, lam, info["edges_shared"], sg["rho"], d)))
            log(f"  stage4 eps={eps:g} seed={seed} done")


# ------------------------------------------------------------------ main
def main():
    log(f"priority {PRIORITY}; python {sys.version.split()[0]}; smoke={SMOKE}; PGM {mr.PGM_COMMIT[:10]}; "
        f"engine {b2.ENGINE}-{b2.ITERS} (decision: {DEC['adopted']})")
    DATA = {nm: data.load(nm) for nm in ["adult", "bank-marketing"]}
    for nm in DATA:
        DATA[nm]["name"] = nm
    DATA["new"] = b2.load_b2()
    DATA["census-income"] = b1.load_large()
    sp = b1.split_check(DATA["new"])
    save(sp, "split_check.csv")
    worst = min(sp, key=lambda r: r["chi2_p"])
    log(f"split check {DATA['new']['name']}: min p {worst['chi2_p']:.2e} (attribute {DATA['new']['cols'][worst['attribute']]}); "
        f"{sum(r['chi2_p'] < 0.001 for r in sp)} below 0.001 (reported, not a stop)")
    run_tests("start")
    t = time.time(); r3 = []
    stage3(DATA["new"], r3); save(r3, "attacks_new.csv"); SEC["stage3"] = time.time() - t
    t = time.time(); r1 = []
    stage1(DATA["adult"], r1); save(r1, "convergence.csv"); SEC["stage1"] = time.time() - t
    apply_ladder("after Stage 1")
    t = time.time(); r2, rr = [], []
    stage2(DATA, r2, rr); save(r2, "main_table.csv"); save(rr, "real_tstr.csv"); SEC["stage2"] = time.time() - t
    t = time.time(); r4 = []
    stage4(DATA["adult"], r4); save(r4, "frontier.csv"); SEC["stage4"] = time.time() - t
    run_tests("end")
    total = (time.time() - T0) / 60
    meta = dict(command="python experiments/run_campaign_b2.py", interpreter=sys.executable, python=sys.version.split()[0],
                priority=PRIORITY, smoke=SMOKE, total_min=total, stage_min={k: v / 60 for k, v in SEC.items()},
                reductions=REDUCTIONS, tests=TESTS, flags={k: v for k, v in FLAGS.items()}, engine_decision=DEC,
                pgm_commit=mr.PGM_COMMIT, new_dataset=dict(name=DATA["new"]["name"], n=DATA["new"]["n"], d=DATA["new"]["d"],
                                                           meta=DATA["new"]["meta"], cols=DATA["new"]["cols"]),
                lambda_star=LSTAR, state={k: v for k, v in STATE.items() if isinstance(v, (int, float))})
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=2, default=str)
    log(f"ALL DONE in {total:.2f} min")


if __name__ == "__main__":
    main()
