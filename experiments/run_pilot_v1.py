"""dpdel PILOT v1 -- one command runs everything: python experiments/run_pilot_v1.py"""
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

from dpdel import accounting as acc  # noqa: E402
from dpdel import attacks, data, deletion, metrics, synth, toy  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.environ.get("DPDEL_OUT") or os.path.join(ROOT, "results", "pilot_v1")
os.makedirs(OUT, exist_ok=True)
SMOKE = os.environ.get("DPDEL_SMOKE") == "1"
BUDGET = 40.0
EPS = [1.0, 4.0]
FLAGS = dict(seeds=[0, 1, 2], trials=200, lams=[0.05, 0.1, 0.25, 0.5, 1.0], stage5_eps=[1.0, 4.0])
if SMOKE:
    FLAGS.update(seeds=[0], trials=12)
N_UTIL = 50
REDUCTIONS, TESTS = [], []
STAGE_SEC = dict(stage4=0.0, stage1=0.0, stage2=0.0, stage3=0.0, stage5=0.0)
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:6.2f} min] {m}", flush=True)


def run_tests(tag):
    t = time.time()
    p = subprocess.run([sys.executable, "-m", "pytest"], cwd=ROOT, capture_output=True, text=True)
    last = (p.stdout.strip().splitlines() or ["?"])[-1]
    TESTS.append(dict(checkpoint=tag, result=last, returncode=p.returncode))
    log(f"pytest [{tag}]: {last} ({time.time() - t:.1f}s)")
    if p.returncode:
        print(p.stdout[-3000:])
        raise SystemExit(f"tests failed at {tag}")


def methods(lams):
    ms = [("NO-UNLEARN", None), ("REGEN", None), ("SUBTRACT", 0.0)]
    return ms + [("OURS", l) for l in lams]


def mlabel(m, l):
    return f"OURS-{l:g}" if m == "OURS" else m


def run_dataset(di, name, D, rows):
    dom = synth.Domain(D["sizes"])
    key = deletion.RowKey(D["sizes"])
    counts = synth.pair_counts(D["X"], dom)
    n, X = D["n"], D["X"]
    for eps in EPS:
        for seed in FLAGS["seeds"]:
            t1 = time.time()
            st = synth.release(counts, dom, eps, n, np.random.default_rng([seed, di, int(eps), 0]))
            xs = np.random.default_rng([seed, di, int(eps), 1]).choice(n, FLAGS["trials"], replace=False)
            freqs = attacks.marg_freqs(st["S"], D["sizes"])
            STAGE_SEC["stage1"] += time.time() - t1
            for t, xi in enumerate(xs):
                x = X[xi]
                rd = np.random.default_rng([seed, di, int(eps), 2, t])
                dec = rd.choice(n - 1, 5, replace=False)
                dec = dec + (dec >= xi)  # decoys from D' (never x's own index)
                C = np.vstack([x[None], X[dec]])
                c_real2 = synth.remove_record(counts, x, dom) if t < N_UTIL else None
                for mi, (m, lam) in enumerate(methods(FLAGS["lams"])):
                    t1 = time.time()
                    rng = np.random.default_rng([seed, di, int(eps), 3, t, mi])
                    new, info = deletion.delete(st, x, m if m in ("NO-UNLEARN", "REGEN") else "C",
                                                dom, rng, lam)
                    rep = info["replaced"]
                    churn_ms, R = deletion.churn_and_removed(st["S"], new["S"], rep, key)
                    STAGE_SEC["stage1"] += time.time() - t1
                    t2 = time.time()
                    if m == "NO-UNLEARN":
                        p1 = p2 = 0.5
                    else:
                        s1, s2 = attacks.scores(R, freqs, C)
                        p1, p2 = attacks.pick_rate(s1), attacks.pick_rate(s2)
                    STAGE_SEC["stage2"] += time.time() - t2
                    ep_r, ep_a = acc.eps_pair(eps, m, lam)
                    row = dict(dataset=name, eps=eps, seed=seed, trial=t, x_index=int(xi),
                               method=mlabel(m, lam), lam=lam, ms=info["ms"],
                               churn_aligned=(rep.size / n) if rep is not None else np.nan,
                               n_replaced=rep.size if rep is not None else np.nan,
                               churn_multiset=churn_ms, n_removed=R.shape[0],
                               tree_changed=bool(info["tree_changed"]), proposals=info["props"],
                               eps_pair_replace=ep_r, eps_pair_addremove=ep_a,
                               pick1=p1, pick2=p2, marg_tv=np.nan, tstr_acc=np.nan)
                    if c_real2 is not None and m != "NO-UNLEARN":
                        t3 = time.time()
                        row["marg_tv"] = metrics.pairwise_tv(new["S"], c_real2, dom)
                        row["tstr_acc"] = metrics.tstr(new["S"], D["Xtest"], D["sizes"], D["target"])
                        STAGE_SEC["stage3"] += time.time() - t3
                    rows.append(row)
            log(f"  {name} eps={eps:g} seed={seed} done")


def sanity(DATA):
    for di, (name, D) in enumerate(DATA.items()):
        dom = synth.Domain(D["sizes"])
        key = deletion.RowKey(D["sizes"])
        counts = synth.pair_counts(D["X"], dom)
        for eps in EPS:
            sg = acc.sigmas(eps, D["d"])
            st = synth.release(counts, dom, eps, D["n"], np.random.default_rng(0))
            out = []
            for m, lam in (("SUBTRACT", 0.0), ("OURS", 1.0), ("REGEN", None)):
                new, info = deletion.delete(st, D["X"][0], "REGEN" if m == "REGEN" else "C",
                                            dom, np.random.default_rng(1), lam)
                cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                ca = "-" if info["replaced"] is None else f"{info['replaced'].size / D['n']:.3f}"
                out.append(f"{mlabel(m, lam)} aligned={ca} multiset={cm:.3f}")
            log(f"SANITY {name}: n={D['n']} d={D['d']} P={sg['P']} eps={eps:g} rho={sg['rho']:.4f} "
                f"sig_sel={sg['sig_sel']:.1f} sig_meas={sg['sig_meas']:.1f}")
            log(f"    tree={st['edges']}")
            log("    " + " | ".join(out))


def stage5(D, rows5):
    dom = synth.Domain(D["sizes"])
    key = deletion.RowKey(D["sizes"])
    counts = synth.pair_counts(D["X"], dom)
    n = D["n"]
    for eps in FLAGS["stage5_eps"]:
        st0 = synth.release(counts, dom, eps, n, np.random.default_rng([0, 0, int(eps), 50]))
        order = np.random.default_rng([0, int(eps), 51]).choice(n, 100, replace=False)
        k0 = key(st0["S"])
        for m, lam in (("OURS", 1.0), ("OURS", 0.1), ("REGEN", None)):
            st = st0
            ever = np.zeros(n, bool)
            for step, xi in enumerate(order):
                rng = np.random.default_rng([0, int(eps), 52, step, 0 if m == "REGEN" else int(lam * 100)])
                new, info = deletion.delete(st, D["X"][xi], "REGEN" if m == "REGEN" else "C", dom, rng, lam)
                rep = info["replaced"]
                cm, _ = deletion.churn_and_removed(st["S"], new["S"], rep, key)
                if rep is None:
                    ever[:] = True
                else:
                    ever[rep] = True
                cum_ms = 1 - deletion.ms_intersection(k0, key(new["S"])) / n
                rows5.append(dict(dataset=D["name"], eps=eps, method=mlabel(m, lam), step=step + 1,
                                  step_churn_aligned=(rep.size / n) if rep is not None else 1.0,
                                  step_churn_multiset=cm, cum_ever_changed=ever.mean(),
                                  cum_multiset_vs_S0=cum_ms, tree_changed=bool(info["tree_changed"]),
                                  ms=info["ms"]))
                st = new
            log(f"  stage5 eps={eps:g} {mlabel(m, lam)}: cum changed {ever.mean():.3f}, "
                f"multiset vs S0 {cum_ms:.3f}")


def main():
    log(f"priority {PRIORITY}; python {sys.version.split()[0]}; smoke={SMOKE}")
    reg = data.registry()
    DATA = {}
    for name in data.DATASETS:
        DATA[name] = data.load(name)  # verifies sha256 + shape
        D = DATA[name]
        log(f"{name}: raw {D['shape_raw']} n(train)={D['n']} test={D['Xtest'].shape[0]} d={D['d']} "
            f"sizes={list(D['sizes'])} sha={reg[name]['sha256'][:12]}")
    sanity(DATA)
    run_tests("before-stage1")

    # Stage 4 first (exactness)
    t = time.time()
    ex = []
    for lam in (0.0, 0.25, 1.0):
        r = toy.run(lam, R=20_000 if SMOKE else 100_000)
        ex.append(r)
        log(f"STAGE 4 lam={lam:g}: chi2 p={r['chi2_p']:.3f} (df {r['chi2_df']}), KS cell p={r['ks_cell_p']:.3f}, "
            f"KS replaced p={r['ks_replaced_p']:.3g}; mean replaced {r['mean_replaced']:.3f} vs N*TV {r['mean_N_tv']:.3f}")
    pd.DataFrame(ex).to_csv(os.path.join(OUT, "exactness.csv"), index=False)
    STAGE_SEC["stage4"] = time.time() - t
    run_tests("after-stage4")

    # Stages 1 (+2, +3 computed on the same trial outputs)
    rows = []
    names = list(DATA)
    for i, name in enumerate(names):
        t = time.time()
        run_dataset(i, name, DATA[name], rows)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "runs.csv"), index=False)
        run_tests(f"after-stage1-3-{name}")
        if i == 0:
            per = (time.time() - t) / DATA[name]["n"]

            def forecast():
                f = 1.0
                f *= len(FLAGS["seeds"]) / 3 * FLAGS["trials"] / 200
                f *= (3 + len(FLAGS["lams"])) / 8
                rest = sum(DATA[nm]["n"] for nm in names[1:]) * per * f
                s5 = 40.0 * len(FLAGS["stage5_eps"])
                return (time.time() - T0 + rest + s5 + 30) / 60

            fc = forecast()
            log(f"FORECAST total = {fc:.1f} min (budget {BUDGET})")
            ladder = [("Stage 5 at eps=4 only", lambda: FLAGS.update(stage5_eps=[4.0])),
                      ("100 trials instead of 200", lambda: FLAGS.update(trials=100)),
                      ("drop lam=0.05", lambda: FLAGS.update(lams=[l for l in FLAGS["lams"] if l != 0.05])),
                      ("seeds {0,1}", lambda: FLAGS.update(seeds=[0, 1]))]
            for nm, fn in ladder:
                if fc <= BUDGET:
                    break
                fn()
                REDUCTIONS.append(f"{nm} (forecast was {fc:.1f} min; applied after {name})")
                fc = forecast()
                log(f"REDUCTION: {nm} -> {fc:.1f} min")

    # Stage 5
    t = time.time()
    rows5 = []
    stage5(DATA["adult"], rows5)
    pd.DataFrame(rows5).to_csv(os.path.join(OUT, "stream.csv"), index=False)
    STAGE_SEC["stage5"] = time.time() - t
    run_tests("after-stage5")

    total = (time.time() - T0) / 60
    meta = dict(command="python experiments/run_pilot_v1.py", interpreter=sys.executable,
                python=sys.version.split()[0], priority=PRIORITY, smoke=SMOKE, total_min=total,
                stage_min={k: v / 60 for k, v in STAGE_SEC.items()}, reductions=REDUCTIONS,
                tests=TESTS, flags={k: v for k, v in FLAGS.items()}, datasets=reg,
                dims={nm: dict(n=DATA[nm]["n"], d=DATA[nm]["d"], sizes=[int(s) for s in DATA[nm]["sizes"]],
                               rowkey_exact=bool(deletion.RowKey(DATA[nm]["sizes"]).exact))
                      for nm in names})
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=2)
    log(f"ALL DONE in {total:.2f} min")
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import report
    report.main(OUT)


if __name__ == "__main__":
    main()
