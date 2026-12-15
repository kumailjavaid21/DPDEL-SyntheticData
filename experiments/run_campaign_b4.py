"""dpdel campaign block 4 -- python experiments/run_campaign_b4.py (outputs -> results/campaign_b4)
Order: (hashes done before) -> tests -> Stage 1 (forecast after eps=1) -> Stage 2 (forecast) -> Stage 3 -> Stage 4."""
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
from dpdel import b1, b2, b3, b4, data, deletion  # noqa: E402
from dpdel import mst_real as mr  # noqa: E402
from dpdel import privbayes as pb  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.environ.get("DPDEL_OUT") or os.path.join(ROOT, "results", "campaign_b4")
os.makedirs(os.path.join(OUT, "cache"), exist_ok=True)
CACHE = b3.Cache(os.path.join(OUT, "cache"))
IDX = os.path.join(OUT, "cache", "pb_arem_index.jsonl")
SMOKE = os.environ.get("DPDEL_SMOKE") == "1"
TARGET, CAP = 35.0, 45.0
EPS = [1.0, 4.0]
LSTAR = float(av.lambda_star_persist())
LSTAR_PB = pb.lambda_star_pb()
b2.ENGINE, b2.ITERS = "RDA", 1000  # real-MST fit path unchanged (b2.fit; adult has no 1-cell tables)
FLAGS = dict(s1_seeds=list(range(10)), s1_trials=3, tpt=10, s2_seeds=[2, 3, 4, 5], s2_trials=2, s3_seeds=[1, 2, 3, 4, 5],
             s3_requests=30, s4=True, s4_seeds=list(range(10)), s4_trials=3)
if SMOKE:
    b2.ITERS = 20
    FLAGS.update(s1_seeds=[0], s1_trials=1, tpt=3, s2_seeds=[2], s2_trials=1, s3_seeds=[1], s3_requests=6, s4_seeds=[0], s4_trials=1)
REDUCTIONS, TESTS, SEC, STATE = [], [], {}, {}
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


def adict(rd, rr, wd, wr, rho):
    return dict(rho_del=rd, rho_rem=rr, rho_del_worst=wd, rho_rem_worst=wr, rho_del_u=rd / rho, rho_rem_u=rr / rho,
                rho_del_worst_u=wd / rho, rho_rem_worst_u=wr / rho, eps_del=av.eps(rd), eps_rem=av.eps(rr),
                eps_del_worst=av.eps(wd), eps_rem_worst=av.eps(wr))


def forecast():
    f = 7.5 if not SMOKE else 0.3
    s1 = 0.0 if STATE.get("s1_done") else STATE["s1_eps1_sec"]
    s2 = 0.0 if STATE.get("s2_done") else 2 * len(FLAGS["s2_seeds"]) * (1 + 6 * FLAGS["s2_trials"] - FLAGS["s2_trials"]) * f
    s3 = 2 * len(FLAGS["s3_seeds"]) * (8 * f + 6)
    per_trial = STATE["s1_eps1_sec"] / (len(FLAGS["s1_seeds"]) * FLAGS["s1_trials"])
    s4 = (4 * len(FLAGS["s4_seeds"]) * FLAGS["s4_trials"] * per_trial * 0.35 + 20) if FLAGS["s4"] else 0.0
    return (time.time() - T0 + s1 + s2 + s3 + s4 + 150) / 60


LADDER = [("1: Stage 4 with seeds 0-4", lambda: FLAGS.update(s4_seeds=[0, 1, 2, 3, 4])),
          ("2: drop Stage 4", lambda: FLAGS.update(s4=False)),
          ("3: Stage 3 with seeds 1-3", lambda: FLAGS.update(s3_seeds=[1, 2, 3])),
          ("4: Stage 2 with seeds 2-3", lambda: FLAGS.update(s2_seeds=[2, 3]))]


def apply_ladder(where):
    fc = forecast()
    log(f"FORECAST ({where}) total = {fc:.1f} min (target {TARGET}, cap {CAP})")
    for lab, fn in LADDER:
        if fc <= TARGET:
            break
        if any(r.startswith(lab) for r in REDUCTIONS):
            continue
        if lab.startswith("4") and STATE.get("s2_done"):
            REDUCTIONS.append(f"{lab}: not applicable (Stage 2 complete)")
            continue
        fn()
        REDUCTIONS.append(f"{lab} (forecast {fc:.1f} min, at {where})")
        fc = forecast()
        log(f"REDUCTION {lab} -> forecast {fc:.1f} min")


def pb_arem_stage(D, di, eps_list, seeds, trials, tpt, with_null, rows, stage_tag, on_eps=None):
    pbd = pb.PBData(D["X"], D["sizes"])
    for eps in eps_list:
        te = time.time()
        sg = pb.sigmas(eps, D["d"], D["n"])
        for seed in seeds:
            b = [80, di, seed, int(eps)]
            old = pb.measure_fresh(pbd, np.zeros((0, D["d"]), np.int64), sg, np.random.default_rng(b + [0]))
            for t in range(trials):
                out, info = b4.arem_trial(pbd, D["X"], D["Xtest"], old, sg, b, t, tpt, LSTAR_PB, with_null=with_null)
                for r in out:
                    rows.append(dict(stage=stage_tag, dataset=D["name"], eps=eps, seed=seed, trial=t, rho=sg["rho"], **r))
                with open(IDX, "a") as fh:  # measurements are a deterministic function of (D, seeds): seeds + indices suffice
                    fh.write(json.dumps(dict(stage=stage_tag, dataset=D["name"], eps=eps, seed=seed, trial=t, **info)) + "\n")
        log(f"  {stage_tag} {D['name']} eps={eps:g}: {time.time() - te:.0f}s ({len(seeds)} seeds x {trials} trials x {tpt} targets)")
        if on_eps:
            on_eps(eps, time.time() - te)


def stage2(D, rows):
    spec = mr.Spec(D["sizes"]); cnt = spec.counts(D["X"]); key = deletion.RowKey(D["sizes"])
    X, n, d = D["X"], D["n"], D["d"]
    lams = [0.1, 0.25, LSTAR, 0.5, 1.0]
    for eps in EPS:
        sg = mr.sigmas(eps, d)
        for seed in FLAGS["s2_seeds"]:
            b = [70, seed, int(eps)]  # block 2 Stage 4 seeding
            st, s0, _ = b2.release(spec, cnt, sg, n, b + [0], b + [1])
            rid0 = f"s2_adult_e{eps:g}_s{seed}_base"
            CACHE.put(rid0, st, kind="fresh", seed_samp=b + [1], state_samp=s0)
            for t in range(FLAGS["s2_trials"]):
                xi = int(np.random.default_rng(b + [2, t]).integers(n)); x = X[xi]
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
                    rd, rr = av.rho_two(kind, lam, info["edges_shared"], sg["rho"], d)
                    wd, wr = av.rho_two_worst(kind, lam, sg["rho"], d)
                    rows.append(dict(eps=eps, seed=seed, trial=t, method=lab, lam=lam, churn_multiset=cm,
                                     edges_shared=info["edges_shared"], frac_edges_shared=info["edges_shared"] / (d - 1),
                                     fit_sec=info["fit_sec"], rho=sg["rho"], source="block4", **adict(rd, rr, wd, wr, sg["rho"])))
            log(f"  stage2 frontier eps={eps:g} seed={seed} done")


def stage3(D, rows, srows):
    spec = mr.Spec(D["sizes"]); cnt = spec.counts(D["X"]); key = deletion.RowKey(D["sizes"])
    X, n, d = D["X"], D["n"], D["d"]
    NR = FLAGS["s3_requests"]; bs = NR // 3
    plans = [("(ii) 3x10 lam=1", "OURS", 1.0, bs, 1), ("(iii) 1x30 lam=1", "OURS", 1.0, NR, 2), ("(v) 3x10 lam*", "OURS", LSTAR, bs, 4)]
    for eps in EPS:
        sg = mr.sigmas(eps, d); e = int(eps)
        for s in FLAGS["s3_seeds"]:
            st0, s0, _ = b2.release(spec, cnt, sg, n, [95, s, e, 0], [95, s, e, 1])
            CACHE.put(f"s3_e{eps:g}_s{s}_base", st0, kind="fresh", seed_samp=[95, s, e, 1], state_samp=s0)
            k0 = key(st0["S"])
            req = np.random.default_rng([95, e, 9, s]).choice(n, NR, replace=False)
            for lab, kind, lam, b_, si in plans:
                st, hist, uc, reg_prev, reg_uc = st0, [set(st0["meas"]["edges"])], [], st0["S"], []
                for u0 in range(0, NR, b_):
                    u = u0 // b_
                    B = req[u0:u0 + b_]
                    sm, ss = [95, e, 10 + si, u0, s], [95, e, 20 + si, u0, s]
                    new, info = b2.delete(spec, st, X[B], kind, sg, lam, sm, ss)
                    CACHE.put(f"s3_e{eps:g}_s{s}_{si}_u{u}", new, kind="coupled", seed_samp=ss, state_samp=info["rng_state_samp"],
                              parent=f"s3_e{eps:g}_s{s}_base" if u == 0 else f"s3_e{eps:g}_s{s}_{si}_u{u - 1}", deleted=B,
                              extra=dict(strategy=lab))
                    cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                    uc.append(cm)
                    hist.append(set(new["meas"]["edges"]))
                    cum = 1 - deletion.ms_intersection(k0, key(new["S"])) / n
                    row = dict(eps=eps, seed=s, strategy=lab, update=u + 1, requests_done=u0 + len(B), update_churn=cm, cum_churn=cum,
                               edges_shared=len(hist[-1] & hist[-2]), regen_update_churn=np.nan, regen_cum_churn=np.nan)
                    if lab.startswith("(ii)"):  # REGEN rows from the same fit (independent sampling, no extra fit)
                        Sr = new["model"].sample(n, np.random.default_rng([95, e, 30, u0, s]))
                        rc, _ = deletion.churn_and_removed(reg_prev, Sr, None, key)
                        row.update(regen_update_churn=rc, regen_cum_churn=1 - deletion.ms_intersection(k0, key(Sr)) / n)
                        reg_uc.append(rc); reg_prev = Sr
                    rows.append(row)
                    st = new
                nrel = len(hist)
                rem = b3.mst_stream_rho(kind, lam, hist, sg["rho"], d)
                remw = b3.mst_stream_worst(kind, lam, nrel, sg["rho"], d)
                dels = [b3.mst_stream_rho(kind, lam, hist, sg["rho"], d, j_del=j) for j in range(1, nrel)]
                delw = [b3.mst_stream_worst(kind, lam, nrel, sg["rho"], d, j_del=j) for j in range(1, nrel)]
                srows.append(dict(eps=eps, seed=s, strategy=lab, lam=lam, batch=b_, updates=nrel - 1, cum_churn=cum,
                                  mean_update_churn=float(np.mean(uc)), regen_mean_batch_churn=float(np.mean(reg_uc)) if reg_uc else np.nan,
                                  rho=sg["rho"], rho_rem=rem, rho_rem_worst=remw, rho_del_max=max(dels), rho_del_worst=max(delw),
                                  eps_rem=av.eps(rem), eps_rem_worst=av.eps(remw), eps_del_max=av.eps(max(dels)),
                                  eps_del_worst=av.eps(max(delw)), source="block4"))
                log(f"  stage3 eps={eps:g} seed={s} {lab}: cum churn {cum:.3f}, eps rem {av.eps(rem):.2f}, eps del {av.eps(max(dels)):.2f}")


def main():
    log(f"priority {PRIORITY}; python {sys.version.split()[0]}; smoke={SMOKE}; real MST {b2.ENGINE}-{b2.ITERS}; "
        f"lambda* {LSTAR:.6f}; lambda*_PB {LSTAR_PB:.6f}")
    DATA = {nm: data.load(nm) for nm in ["adult", "bank-marketing", "mushroom"]}
    for nm in DATA:
        DATA[nm]["name"] = nm
    DATA["electricity"] = b2.load_b2()
    DATA["census-income"] = b1.load_large()
    run_tests("start")
    t = time.time(); r1 = []

    def on_eps(eps, sec):
        if eps == 1.0:
            STATE["s1_eps1_sec"] = sec
            apply_ladder("after Stage 1 eps=1")

    pb_arem_stage(DATA["census-income"], 3, EPS, FLAGS["s1_seeds"], FLAGS["s1_trials"], FLAGS["tpt"], True, r1, "stage1", on_eps)
    save(r1, "arem_census_targets.csv"); SEC["stage1"] = time.time() - t; STATE["s1_done"] = True
    t = time.time(); r2 = []; stage2(DATA["adult"], r2); save(r2, "frontier_new.csv"); SEC["stage2"] = time.time() - t
    STATE["s2_done"] = True
    apply_ladder("after Stage 2")
    t = time.time()
    r3, s3 = [], []
    stage3(DATA["adult"], r3, s3); save(r3, "stream_new_updates.csv"); save(s3, "stream_new.csv"); SEC["stage3"] = time.time() - t
    if FLAGS["s4"]:
        t = time.time(); r4 = []
        for di, nm in ((0, "adult"), (1, "bank-marketing"), (2, "electricity"), (4, "mushroom")):
            pb_arem_stage(DATA[nm], di, [4.0], FLAGS["s4_seeds"], FLAGS["s4_trials"], FLAGS["tpt"], False, r4, "stage4")
            save(r4, "pb_arem_targets.csv")
        SEC["stage4"] = time.time() - t
    run_tests("end")
    total = (time.time() - T0) / 60
    meta = dict(command="python experiments/run_campaign_b4.py", interpreter=sys.executable, python=sys.version.split()[0],
                priority=PRIORITY, smoke=SMOKE, total_min=total, stage_min={k: v / 60 for k, v in SEC.items()},
                reductions=REDUCTIONS, tests=TESTS, flags=FLAGS, lambda_star=LSTAR, lambda_star_pb=LSTAR_PB,
                engine=b2.ENGINE, iters=b2.ITERS, pgm_commit=mr.PGM_COMMIT)
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=2, default=str)
    log(f"ALL DONE in {total:.2f} min")


if __name__ == "__main__":
    main()
