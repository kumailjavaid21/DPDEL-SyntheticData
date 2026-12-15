"""dpdel PILOT v2 -- one command: python experiments/run_pilot_v2.py  (outputs -> results/pilot_v2)"""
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

from dpdel import attacks, data, deletion, metrics, synth, toy_v2, v2  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.environ.get("DPDEL_OUT") or os.path.join(ROOT, "results", "pilot_v2")
os.makedirs(OUT, exist_ok=True)
SMOKE = os.environ.get("DPDEL_SMOKE") == "1"
BUDGET = 45.0
EPS = [1.0, 4.0]
SEEDS = [0, 1, 2, 3, 4]
FLAGS = dict(stage1_trials=100, stage2_k=[1, 10, 100, 1000], stage4_trials=30, budget_split=True,
             util_trials=20, stage2_trials=20)
if SMOKE:
    SEEDS = [0, 1]
    FLAGS.update(stage1_trials=6, stage4_trials=4, stage2_trials=3, util_trials=3)
REDUCTIONS, TESTS = [], []
SEC = {}
T0 = time.time()
N_DEC = 5


def log(m):
    print(f"[{(time.time() - T0) / 60:6.2f} min] {m}", flush=True)


def run_tests(tag):
    p = subprocess.run([sys.executable, "-m", "pytest"], cwd=ROOT, capture_output=True, text=True)
    last = (p.stdout.strip().splitlines() or ["?"])[-1]
    TESTS.append(dict(checkpoint=tag, result=last, returncode=p.returncode))
    log(f"pytest [{tag}]: {last}")
    if p.returncode:
        print(p.stdout[-3000:])
        raise SystemExit(f"tests failed at {tag}")


# (label, kind, lam_sel, lam_meas, release key)
def methods():
    m = [("REGEN", "REGEN", 1.0, 1.0, "base"), ("SUBTRACT", "C", 0.0, 0.0, "base"),
         ("OURS-1", "C", 1.0, 1.0, "base"), ("OURS-0.1", "C", 0.1, 0.1, "base"),
         ("SPLIT", "C", 0.1, 1.0, "base")]
    if FLAGS["budget_split"]:
        m.append(("OURS-1@sel0.4", "C", 1.0, 1.0, "sel04"))
    return m


def evaluate_deletion(st, Xb, x, C, kind, ls, lm, dom, key, freqs, rng):
    new, info = v2.delete_v2(st, Xb, kind, dom, rng, ls, lm)
    rep = info["replaced"]
    churn_ms, R = deletion.churn_and_removed(st["S"], new["S"], rep, key)
    s1, s2 = attacks.scores(R, freqs, C)
    Rs, Rm = v2.amarg_R(st, new, x, dom, ls, lm)
    pm = attacks.pick_rate(v2.amarg_scores(Rs, Rm, C, dom))
    ep_r, ep_a = v2.eps_pair_v2(st["sg"], kind, ls, lm)
    return new, dict(churn_multiset=churn_ms, churn_aligned=(rep.size / st["S"].shape[0]) if rep is not None else np.nan,
                     n_removed=R.shape[0], tree_changed=bool(info["tree_changed"]), ms=info["ms"],
                     pick_syn1=attacks.pick_rate(s1), pick_syn2=attacks.pick_rate(s2), pick_marg=pm,
                     eps_pair_replace=ep_r, eps_pair_addremove=ep_a)


def decoys(rng, n, excl, m=N_DEC):
    excl = np.unique(excl)
    pool = rng.choice(n, m + excl.size + 8, replace=False)
    pool = pool[~np.isin(pool, excl)]
    return pool[:m]


def stage1_dataset(di, name, D, rows):
    dom = synth.Domain(D["sizes"])
    key = deletion.RowKey(D["sizes"])
    counts = synth.pair_counts(D["X"], dom)
    n, X = D["n"], D["X"]
    for eps in EPS:
        for seed in SEEDS:
            rels = {"base": v2.release_v2(counts, dom, eps, n, np.random.default_rng([seed, di, int(eps), 0]), 0.2)}
            if FLAGS["budget_split"]:
                rels["sel04"] = v2.release_v2(counts, dom, eps, n, np.random.default_rng([seed, di, int(eps), 0, 4]), 0.4)
            freqs = {k: attacks.marg_freqs(s["S"], D["sizes"]) for k, s in rels.items()}
            xs = np.random.default_rng([seed, di, int(eps), 1]).choice(n, FLAGS["stage1_trials"], replace=False)
            for t, xi in enumerate(xs):
                x = X[xi]
                dec = decoys(np.random.default_rng([seed, di, int(eps), 2, t]), n, [xi])
                C = np.vstack([x[None], X[dec]])
                c_real2 = synth.remove_record(counts, x, dom) if t < FLAGS["util_trials"] else None
                for mi, (lab, kind, ls, lm, rk) in enumerate(methods()):
                    rng = np.random.default_rng([seed, di, int(eps), 3, t, mi])
                    new, r = evaluate_deletion(rels[rk], x[None], x, C, kind, ls, lm, dom, key, freqs[rk], rng)
                    r.update(dataset=name, eps=eps, seed=seed, trial=t, method=lab, lam_sel=ls, lam_meas=lm,
                             sel_frac=rels[rk]["sg"]["sel_frac"], marg_tv=np.nan, tstr_acc=np.nan)
                    if c_real2 is not None and lab in ("REGEN", "OURS-1", "SPLIT"):
                        r["marg_tv"] = metrics.pairwise_tv(new["S"], c_real2, dom)
                        r["tstr_acc"] = metrics.tstr(new["S"], D["Xtest"], D["sizes"], D["target"])
                    rows.append(r)
        log(f"  stage1 {name} eps={eps:g} done")


def stage2(DATA, rows):
    for di, name in enumerate(["adult", "bank-marketing"]):
        D = DATA[name]
        dom = synth.Domain(D["sizes"])
        key = deletion.RowKey(D["sizes"])
        counts = synth.pair_counts(D["X"], dom)
        n, X = D["n"], D["X"]
        kmax = max(FLAGS["stage2_k"])
        for eps in EPS:
            for seed in SEEDS:
                st = v2.release_v2(counts, dom, eps, n, np.random.default_rng([seed, di, int(eps), 20]))
                freqs = attacks.marg_freqs(st["S"], D["sizes"])
                for t in range(FLAGS["stage2_trials"]):
                    perm = np.random.default_rng([seed, di, int(eps), 21, t]).choice(n, kmax, replace=False)
                    x = X[perm[0]]
                    for k in FLAGS["stage2_k"]:
                        B = perm[:k]
                        dec = decoys(np.random.default_rng([seed, di, int(eps), 22, t, k]), n, B)
                        C = np.vstack([x[None], X[dec]])
                        for mi, (lab, lam) in enumerate((("OURS-1", 1.0), ("OURS-0.1", 0.1))):
                            rng = np.random.default_rng([seed, di, int(eps), 23, t, k, mi])
                            _, r = evaluate_deletion(st, X[B], x, C, "C", lam, lam, dom, key, freqs, rng)
                            r.update(dataset=name, eps=eps, seed=seed, trial=t, k=k, method=lab)
                            rows.append(r)
            log(f"  stage2 {name} eps={eps:g} done")


def stage3(D, rows):
    dom = synth.Domain(D["sizes"])
    key = deletion.RowKey(D["sizes"])
    counts = synth.pair_counts(D["X"], dom)
    n, X = D["n"], D["X"]
    for eps in EPS:
        st0 = v2.release_v2(counts, dom, eps, n, np.random.default_rng([0, 0, int(eps), 30]))
        k0 = key(st0["S"])
        req = np.random.default_rng([0, int(eps), 31]).choice(n, 100, replace=False)
        plans = {"(i) 100 singles OURS-1": ("C", [req[i:i + 1] for i in range(100)]),
                 "(ii) 10 batches of 10 OURS-1": ("C", [req[i:i + 10] for i in range(0, 100, 10)]),
                 "(iii) 1 batch of 100 OURS-1": ("C", [req]),
                 "(iv) REGEN per request": ("REGEN", [req[i:i + 1] for i in range(100)])}
        for si, (lab, (kind, batches)) in enumerate(plans.items()):
            st = st0
            for u, B in enumerate(batches):
                rng = np.random.default_rng([0, int(eps), 32, si, u])
                new, info = v2.delete_v2(st, X[B], kind, dom, rng, 1.0, 1.0)
                cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                cum = 1 - deletion.ms_intersection(k0, key(new["S"])) / n
                rows.append(dict(dataset=D["name"], eps=eps, strategy=lab, update=u + 1,
                                 requests_done=int(sum(len(b) for b in batches[:u + 1])),
                                 update_churn_multiset=cm, cum_churn_vs_original=cum,
                                 tree_changed=bool(info["tree_changed"]), ms=info["ms"]))
                st = new
            log(f"  stage3 eps={eps:g} {lab}: churn vs original {cum:.3f}")


def stage4(D, rows):
    key = deletion.RowKey(D["sizes"])
    dom = synth.Domain(D["sizes"])
    for eps in EPS:
        for nn in (5000, 10000, 20000, D["n"]):
            for seed in SEEDS:
                g = np.random.default_rng([seed, int(eps), 40, nn])
                idx = np.sort(g.choice(D["n"], nn, replace=False)) if nn < D["n"] else np.arange(D["n"])
                X = D["X"][idx]
                counts = synth.pair_counts(X, dom)
                st = v2.release_v2(counts, dom, eps, nn, np.random.default_rng([seed, int(eps), 41, nn]))
                xs = g.choice(nn, FLAGS["stage4_trials"], replace=False)
                for t, xi in enumerate(xs):
                    for mi, (lab, kind) in enumerate((("REGEN", "REGEN"), ("OURS-1", "C"))):
                        rng = np.random.default_rng([seed, int(eps), 42, nn, t, mi])
                        new, info = v2.delete_v2(st, X[xi:xi + 1], kind, dom, rng, 1.0, 1.0)
                        cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                        rows.append(dict(dataset="adult", eps=eps, n=nn, seed=seed, trial=t, method=lab,
                                         churn_multiset=cm, tree_changed=bool(info["tree_changed"])))
            log(f"  stage4 eps={eps:g} n={nn} done")


def save(rows, fn):
    pd.DataFrame(rows).to_csv(os.path.join(OUT, fn), index=False)


def main():
    log(f"priority {PRIORITY}; python {sys.version.split()[0]}; smoke={SMOKE}")
    reg = data.registry()
    DATA = {nm: data.load(nm) for nm in data.DATASETS}  # re-verifies sha256 + shape
    for nm, D in DATA.items():
        log(f"{nm}: n={D['n']} d={D['d']} sha256 OK ({reg[nm]['sha256'][:12]})")
    run_tests("start")

    # Stage 5 (exactness) first
    t = time.time()
    R = 20_000 if SMOKE else 100_000
    ex = [toy_v2.run(0.25, 0.25, k=3, R=R, label="BATCH k=3 lam=0.25"),
          toy_v2.run(1.0, 1.0, k=3, R=R, label="BATCH k=3 lam=1"),
          toy_v2.run(0.1, 1.0, k=1, R=R, label="SPLIT lam_sel=0.1 lam_meas=1")]
    for r in ex:
        log(f"STAGE 5 {r['config']}: chi2 p={r['chi2_p']:.3f}, KS cell p={r['ks_cell_p']:.3f}, "
            f"replaced {r['mean_replaced']:.3f} vs N*TV {r['mean_N_tv']:.3f}")
    save(ex, "exactness.csv")
    SEC["stage5"] = time.time() - t
    run_tests("after-stage5")

    # Stage 1
    rows1 = []
    t = time.time()
    for di, nm in enumerate(data.DATASETS):
        ta = time.time()
        stage1_dataset(di, nm, DATA[nm], rows1)
        save(rows1, "runs.csv")
        if nm == "adult":
            adult_sec = time.time() - ta
            ms_ours = np.mean([r["ms"] for r in rows1 if r["method"] == "OURS-1"])

            def forecast():
                f1 = FLAGS["stage1_trials"] / 100 * (len(methods()) / 6)
                rest1 = adult_sec * f1 * (DATA["bank-marketing"]["n"] + 0.5 * DATA["mushroom"]["n"]) / DATA["adult"]["n"]
                n2 = 2 * 2 * len(SEEDS) * FLAGS["stage2_trials"] * 2
                s2 = n2 * sum((ms_ours + 25) / 1000 for _ in FLAGS["stage2_k"])
                s3 = 2 * 211 * (ms_ours + 30) / 1000
                s4 = 2 * len(SEEDS) * FLAGS["stage4_trials"] * 2 * (ms_ours + 15) / 1000 * (5 + 10 + 20 + 39) / 39
                return (time.time() - T0 + rest1 + s2 + s3 + s4 + 60) / 60

            fc = forecast()
            log(f"FORECAST total = {fc:.1f} min (budget {BUDGET})")
            ladder = [("Stage 2 k in {1,100,1000}", lambda: FLAGS.update(stage2_k=[1, 100, 1000])),
                      ("Stage 4 with 15 trials", lambda: FLAGS.update(stage4_trials=15)),
                      ("Stage 1 with 60 trials", lambda: FLAGS.update(stage1_trials=60)),
                      ("drop 0.4/0.6 budget split", lambda: FLAGS.update(budget_split=False))]
            for lab, fn in ladder:
                if fc <= BUDGET:
                    break
                fn()
                REDUCTIONS.append(f"{lab} (forecast was {fc:.1f} min; applied after Stage 1 adult)")
                fc = forecast()
                log(f"REDUCTION: {lab} -> {fc:.1f} min")
    SEC["stage1"] = time.time() - t
    run_tests("after-stage1")

    for nm_, fn_, func, args in (("stage2", "batch.csv", stage2, (DATA,)),
                                 ("stage3", "stream.csv", stage3, (DATA["adult"],)),
                                 ("stage4", "regime.csv", stage4, (DATA["adult"],))):
        t = time.time()
        rows = []
        func(*args, rows)
        save(rows, fn_)
        SEC[nm_] = time.time() - t
        run_tests(f"after-{nm_}")

    total = (time.time() - T0) / 60
    meta = dict(command="python experiments/run_pilot_v2.py", interpreter=sys.executable,
                python=sys.version.split()[0], priority=PRIORITY, smoke=SMOKE, total_min=total,
                stage_min={k: v / 60 for k, v in SEC.items()}, reductions=REDUCTIONS, tests=TESTS,
                flags=FLAGS, seeds=SEEDS, datasets=reg)
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=2)
    log(f"ALL DONE in {total:.2f} min")
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import report_v2
    report_v2.main(OUT)


if __name__ == "__main__":
    main()
