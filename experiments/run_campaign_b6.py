"""dpdel campaign block 6 -- python experiments/run_campaign_b6.py (outputs -> results/campaign_b6). No figures.
Order: hashes (done before, hashes_before.json) -> pytest (tests 1-3 + earlier) -> tests 4-5 -> Stage A (forecast after
its first block) -> Stage B -> forecast for Part 2 -> Stage C -> Stage D -> test 6 -> Stage E (serial) -> pytest end.
One trajectory function serves every stage; it takes the seed map and the deletion schedule as inputs (PI decision), so
test 4 replays block 5 Stage 4 (legacy seed map) through the same code path that runs block 6 (CRN seed map)."""
import os
import sys

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[_v] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dpdel import env  # noqa: E402

PRIORITY = env.lower_priority()

import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pickle  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import tracemalloc  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dpdel import accounting as acc  # noqa: E402
from dpdel import acs, b1, b2, couple_v2, data, deletion, mst_pub  # noqa: E402
from dpdel import downstream as dsm  # noqa: E402
from dpdel import mst_real as mr  # noqa: E402
from dpdel import noise_designs as ND  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.environ.get("DPDEL_OUT") or os.path.join(ROOT, "results", "campaign_b6")
CACHE_DIR = os.path.join(OUT, "cache")
ACS_CACHE = os.path.join(ROOT, "results", "campaign_b6", "cache")
os.makedirs(os.path.join(CACHE_DIR, "tasks"), exist_ok=True)
os.makedirs(ACS_CACHE, exist_ok=True)
SMOKE = os.environ.get("DPDEL_SMOKE") == "1"
TARGET, CAP = 120.0, 180.0
b2.ENGINE, b2.ITERS = "RDA", 1000
TRIPLE_SEED = 20261209
STAGE_CODE = {"A": 1, "B": 1, "C": 3, "D": 4, "E": 5}   # Stage B re-uses Stage A's seeds (CRN with its kappa=0/0.2 runs)
DS_CODE = {"adult": 0, "bank-marketing": 1, "census-income": 2, "acs": 3}
DESIGN_METHODS = {"I": [("REGEN", False), ("OURS-1", True)], "tree": [("TREE-IND", False), ("TREE-COUPLE", True)],
                  "nsr": [("NSR-COUPLE", True)], "ar": [("AR-COUPLE", True)], "opt": [("OPT-COUPLE", True)],
                  "stab0.2": [("STAB-COUPLE", True)], "stab0.1": [("STAB-COUPLE", True)], "stab0.4": [("STAB-COUPLE", True)],
                  "stab1.0": [("STAB-COUPLE", True)], "oracle": [("ORACLE-COUPLE", True)]}
A_DESIGNS = ["I", "tree", "nsr", "ar", "opt", "stab0.2"]
FLAGS = dict(A_seeds={"adult": [0, 1, 2], "bank-marketing": [0, 1, 2], "census-income": [0, 1]},
             A_eps={"adult": [2, 8], "bank-marketing": [2, 8], "census-income": [8, 2]}, A_K=10, A_per_update=10,
             B_kappa=[0.1, 0.4, 1.0], B_seeds=[0, 1, 2], C_seeds=[0, 1, 2], C_designs=["I", "ar", "opt", "stab0.2"], C_K=30,
             D_seeds=[0, 1, 2], D_regimes=["UNIFORM", "RARE", "COHORT"],
             E_n=[50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000], E_d=[10, 20, 30, 40], E_seeds=[0, 1],
             E_N=[50_000, 250_000, 1_000_000, 2_000_000], E_K=5, E_eps=4, E_tstr_rows=100_000)
if SMOKE:
    b2.ITERS = 20
    FLAGS.update(A_seeds={"adult": [0], "bank-marketing": [0], "census-income": [0]}, A_eps={"adult": [8], "bank-marketing": [8], "census-income": [8]},
                 A_K=3, B_kappa=[1.0], B_seeds=[0], C_seeds=[0], C_K=4, D_seeds=[0], E_n=[50_000, 100_000], E_d=[10, 20],
                 E_seeds=[0, 1], E_N=[50_000, 100_000], E_K=2)
REDUCTIONS, TESTS, SEC, STATE, FORECASTS = [], [], {}, {}, []
T0 = time.time()
LOGF = os.path.join(OUT, "console.log")


def log(m):
    s = f"[{(time.time() - T0) / 60:7.2f} min] {m}"
    print(s, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def save(rows, fn):
    pd.DataFrame(rows).to_csv(os.path.join(OUT, fn), index=False)


def run_pytest(tag, extra=None, envx=None):
    t = time.time()
    e = dict(os.environ)
    e.update(envx or {})
    p = subprocess.run([sys.executable, "-m", "pytest", "-q"] + (extra or []), cwd=ROOT, capture_output=True, text=True, env=e)
    last = (p.stdout.strip().splitlines() or ["?"])[-1]
    TESTS.append(dict(checkpoint=tag, result=last, returncode=p.returncode, sec=time.time() - t))
    log(f"pytest [{tag}]: {last}")
    if p.returncode:
        print(p.stdout[-4000:])
        raise SystemExit(f"tests failed at {tag}")


# ------------------------------------------------------------------ lifetime accounting
def sg_lifetime(eps_total, c, d):
    """Equal lifetime budget: rho_total from the codebase's conversion (accounting.rho_from_eps, the inverse of
    accounting.eps_from_rho behind tab_longhorizon's lifetime eps); per-release rho_m = rho_total / c; sigmas as
    mst_pub.sigmas (rho_m/2 to the d one-way tables, rho_m/2 to the d-1 tree tables, Delta^2 = 2)."""
    rho_total = acc.rho_from_eps(eps_total)
    rho_m = rho_total / c
    return dict(rho=rho_m, sig1=float(np.sqrt(d / (rho_m / 2))), sig2=float(np.sqrt((d - 1) / (rho_m / 2))),
                eps=acc.eps_from_rho(rho_m), rho_total=rho_total, eps_total=float(eps_total), c=float(c))


_DESIGN_CACHE = {}


def get_design(name, K):
    k = (name, K)
    if k not in _DESIGN_CACHE:
        _DESIGN_CACHE[k] = ND.design(name, K)
    return _DESIGN_CACHE[k]


# ------------------------------------------------------------------ seed maps
class CRN:
    """Block 6: every RNG from (stage, dataset, budget, seed[, extra]); identical across noise designs (CRN)."""

    def __init__(self, *base):
        self.base = [int(b) for b in base]

    def g(self, tag, *x):
        return np.random.default_rng([tag] + self.base + [int(v) for v in x])

    def deletions(self, *x):
        return self.g(601, *x)

    def noise(self):
        return self.g(602)

    def s0(self, mi):
        return self.g(603)

    def indep(self, t):
        return self.g(604, t)

    def couple(self, mi, t):
        return self.g(605, t)


class Legacy:
    """Block 5 Stage 4's seeds (run_campaign_b5.stage4): noise [183, seed, e, ci], first sample [184, seed, e, ci],
    coupling [185, seed, e, mi, t], independent resample [186, seed, e, t]."""

    def __init__(self, seed, e, ci):
        self.seed, self.e, self.ci = seed, e, ci

    def noise(self):
        return np.random.default_rng([183, self.seed, self.e, self.ci])

    def s0(self, mi):
        return np.random.default_rng([184, self.seed, self.e, self.ci])

    def indep(self, t):
        return np.random.default_rng([186, self.seed, self.e, t])

    def couple(self, mi, t):
        return np.random.default_rng([185, self.seed, self.e, mi, t])


# ------------------------------------------------------------------ dataset context (cached per process)
_DATA, _CTX = {}, {}


def get_data(name):
    if name not in _DATA:
        if name == "census-income":
            D = b1.load_large()
        else:
            D = data.load(name)
        D["name"] = name
        _DATA[name] = D
    return _DATA[name]


def draw_triples(d, edges, k=30):
    """30 held-out 3-way triples from H's attributes (rng 20261209): no tree (workload) edge among a triple's pairs."""
    E = {tuple(sorted(e)) for e in edges}
    cand = [tr for tr in itertools.combinations(range(d), 3)
            if not any(tuple(sorted(p)) in E for p in itertools.combinations(tr, 2))]
    pick = np.random.default_rng(TRIPLE_SEED).choice(len(cand), size=min(k, len(cand)), replace=False)
    return [cand[i] for i in sorted(pick)]


def tri_counts(X, sizes, tr):
    a, b, c = tr
    idx = (X[:, a].astype(np.int64) * int(sizes[b]) + X[:, b]) * int(sizes[c]) + X[:, c]
    return np.bincount(idx, minlength=int(sizes[a] * sizes[b] * sizes[c])).astype(float)


def get_ctx(name):
    if name not in _CTX:
        D = get_data(name)
        X, H, sz, tg = D["X"], D["Xtest"], np.asarray(D["sizes"]), D["target"]
        spec = mr.Spec(sz)
        edges = mst_pub.select_tree_public(spec, H)
        triples = draw_triples(spec.d, edges)
        _CTX[name] = dict(name=name, X=X, H=H, sizes=sz, tg=tg, n=X.shape[0], d=spec.d, spec=spec, edges=edges,
                          key=deletion.RowKey(sz), scale=dsm.h_scale(H, sz, tg), triples=triples,
                          cnt0=acs.workload_counts(X, sz, edges), tri0=[tri_counts(X, sz, tr) for tr in triples],
                          yH=H[:, tg])
    return _CTX[name]


# ------------------------------------------------------------------ metrics
def tv_vec(a, b):
    sa, sb = a.sum(), b.sum()
    return 0.5 * float(np.abs(a / sa - b / sb).sum())


def release_metrics(ctx, S, cnt_t, tri_t):
    sz, edges = ctx["sizes"], ctx["edges"]
    syn = acs.workload_counts(S, sz, edges)
    tv1 = float(np.mean([tv_vec(syn[0][j], cnt_t[0][j]) for j in range(len(sz))]))
    tv2 = float(np.mean([tv_vec(syn[1][e], cnt_t[1][e]) for e in edges]))
    tv3 = float(np.mean([tv_vec(tri_counts(S, sz, tr), tri_t[i]) for i, tr in enumerate(ctx["triples"])]))
    return dict(tv1=tv1, tv2=tv2, marg_tv=(tv1 + tv2) / 2, tv3=tv3)


# ------------------------------------------------------------------ the trajectory (all stages)
def trajectory(ctx, S_cor, c, sg, schedule, seeds, methods, N=None, oracle=False, cohort=None, metrics_on=True,
               K=None, c_opt=None, info=None, timers=None):
    """One noise design's releases t = 0..R-1 and every method that uses them.
    schedule[t-1] = row indices of X deleted at update t. methods = [(label, coupled, mi)]."""
    X, sz, edges, spec, key = ctx["X"], ctx["sizes"], ctx["edges"], ctx["spec"], ctx["key"]
    R = len(schedule) + 1
    N = ctx["n"] if N is None else N
    info = info or {}
    tm = time.perf_counter()
    cnts, tris, ntr = [ctx["cnt0"]], [ctx["tri0"]], [ctx["n"]]
    for t in range(1, R):
        XB = X[schedule[t - 1]]
        cnts.append(acs.workload_sub(cnts[-1], XB, sz, edges))
        if metrics_on:
            tris.append([tris[-1][i] - tri_counts(XB, sz, tr) for i, tr in enumerate(ctx["triples"])])
        ntr.append(ntr[-1] - XB.shape[0])
    count_sec = time.perf_counter() - tm
    tm = time.perf_counter()
    paths = None if oracle else mst_pub.noise_paths(spec, edges, S_cor, sg, seeds.noise())
    noise_sec = time.perf_counter() - tm
    models, fit_sec = [], []
    for t in range(R):
        if oracle:
            meas = dict(y1=[cnts[t][0][j] for j in range(spec.d)], y2={e: cnts[t][1][e] for e in edges}, edges=list(edges))
        else:
            meas = mst_pub.measurements(spec, cnts[t], paths, t)
        tm = time.perf_counter()
        models.append(mst_pub.fit(spec, meas, sg))
        fit_sec.append(time.perf_counter() - tm)
    rows = []
    for (lab, coupled, mi) in methods:
        tm = time.perf_counter()
        S0 = models[0].sample(N, seeds.s0(mi))
        s0_sec = time.perf_counter() - tm
        Scur, lpcur = S0, models[0].logp(S0)
        kS0 = key(S0)
        prev = None
        for t in range(R):
            samp_sec = cpl_sec = 0.0
            stc = {}
            if t == 0:
                Snew, upd, pos = S0, 0.0, 0.0
                samp_sec = s0_sec
            elif coupled:
                tm = time.perf_counter()
                Snew, lpn, rep, stc = couple_v2.couple(Scur, lpcur, models[t - 1], models[t], seeds.couple(mi, t))
                cpl_sec = time.perf_counter() - tm
                upd = deletion.churn_and_removed(Scur, Snew, rep, key)[0]
                lpcur = lpn
            else:
                tm = time.perf_counter()
                Snew = models[t].sample(N, seeds.indep(t))
                samp_sec = time.perf_counter() - tm
                upd = deletion.churn_and_removed(Scur, Snew, None, key)[0]
                lpcur = models[t].logp(Snew)
            if t:
                pos = float(np.mean(np.any(Snew != Scur, axis=1)))
            cum = 1 - deletion.ms_intersection(kS0, key(Snew)) / N
            lag1 = float(S_cor[t - 1, t]) if (t and S_cor is not None) else np.nan
            row = dict(info, method=lab, t=t, update_churn=upd, positional_churn=pos, cum_churn=cum, n_t=ntr[t], N=N,
                       c=c, rho_m=sg["rho"], eps_m=sg["eps"], rho_total=sg.get("rho_total", np.nan),
                       sigma_ratio_opt=(math.sqrt(c / c_opt) if (c_opt and np.isfinite(c)) else np.nan), lag1=lag1,
                       pred_disp=(math.sqrt(2 * c * (1 - lag1)) if (t and np.isfinite(c)) else np.nan),
                       count_sec=count_sec / max(R - 1, 1) if t else 0.0, noise_sec=noise_sec / R, fit_sec=fit_sec[t],
                       sample_sec=samp_sec, couple_sec=cpl_sec, proposals=stc.get("proposals", 0),
                       replaced=stc.get("replaced", 0), exhaustions=stc.get("exhaustions", 0),
                       max_proposals_per_row=stc.get("max_proposals_per_row", 0))
            if metrics_on:
                tm = time.perf_counter()
                row.update(release_metrics(ctx, Snew, cnts[t], tris[t]))
                lr = dsm.fit_lr(Snew, sz, ctx["tg"], ctx["scale"])
                yhat, p = dsm.predict(lr, ctx["H"], sz, ctx["tg"], ctx["scale"])
                u = dsm.utility(yhat, p, ctx["yH"])
                row.update(tstr_acc=u["accuracy"], tstr_bacc=u["balanced_accuracy"], tstr_auroc=u["auroc"], tstr_f1=u["macro_f1"],
                           pfr_lr=float(np.mean(yhat != prev[0])) if prev is not None else np.nan,
                           pd_lr=float(np.mean(np.abs(p - prev[1]))) if prev is not None else np.nan)
                if cohort is not None:
                    j, v = cohort
                    row.update(cohort_share_syn=float(np.mean(Snew[:, j] == v)), cohort_share_real=float(cnts[t][0][j][v] / ntr[t]))
                prev = (yhat, p)
                row["metrics_sec"] = time.perf_counter() - tm
            rows.append(row)
            Scur = Snew
    return rows


# ------------------------------------------------------------------ deletion schedules
def schedule_uniform(n, K, per, g):
    perm = g.permutation(n)[:K * per]
    return [perm[per * t:per * (t + 1)] for t in range(K)]


def h_freq_logscore(X, H, sz):
    s = np.zeros(X.shape[0])
    for j in range(X.shape[1]):
        f = np.bincount(H[:, j], minlength=int(sz[j])) / H.shape[0]
        with np.errstate(divide="ignore"):
            s += np.log(f)[X[:, j]]
    return s


def cohort_value(H, sz):
    best = None
    for j in range(H.shape[1]):
        sh = np.bincount(H[:, j], minlength=int(sz[j])) / H.shape[0]
        for v in range(int(sz[j])):
            dv = abs(sh[v] - 0.20)
            if best is None or dv < best[0]:
                best = (dv, j, v, float(sh[v]))
    return best[1], best[2], best[3]


def schedule_regime(ctx, regime, K, per, g):
    X, H, sz, n = ctx["X"], ctx["H"], ctx["sizes"], ctx["n"]
    if regime == "UNIFORM":
        return schedule_uniform(n, K, per, g)
    if regime == "RARE":
        sc = h_freq_logscore(X, H, sz)
        tie = g.random(n)
        order = np.lexsort((tie, sc))          # increasing product of H frequencies, ties by the trial seed
        sel = order[:K * per]
        return [sel[per * t:per * (t + 1)] for t in range(K)]
    if regime == "COHORT":
        j, v, _ = cohort_value(H, sz)
        mem = np.flatnonzero(X[:, j] == v)
        sel = mem[g.permutation(mem.size)[:K * per]]
        return [sel[per * t:per * (t + 1)] for t in range(K)]
    raise ValueError(regime)


# ------------------------------------------------------------------ one task = one trajectory
def task_id(tk):
    return "_".join(str(tk[k]) for k in ("stage", "dataset", "eps_total", "seed", "design", "K") if k in tk) + \
        (f"_{tk['regime']}" if tk.get("regime") else "")


def run_task(tk):
    t0 = time.time()
    ctx = get_ctx(tk["dataset"])
    K = tk["K"]
    stage = tk["stage"]
    base = (STAGE_CODE[stage], DS_CODE[tk["dataset"]], int(tk["eps_total"]), tk["seed"])
    seeds = CRN(*base)
    c_opt = get_design("opt", K)[1]
    if tk["design"] == "oracle":
        S_cor, c = None, np.nan
        sg = sg_lifetime(tk["eps_total"], get_design("I", K)[1], ctx["d"])   # weights only; no noise is added
    else:
        S_cor, c = get_design(tk["design"], K)
        sg = sg_lifetime(tk["eps_total"], c, ctx["d"])
    per = tk.get("per_update", 10)
    if tk.get("regime"):
        ri = FLAGS["D_regimes"].index(tk["regime"])
        sched = schedule_regime(ctx, tk["regime"], K, per, seeds.deletions(ri))
    else:
        sched = schedule_uniform(ctx["n"], K, per, seeds.deletions())
    cohort = None
    if tk.get("regime") == "COHORT":
        j, v, _ = cohort_value(ctx["H"], ctx["sizes"])
        cohort = (j, v)
    info = dict(stage=stage, dataset=tk["dataset"], eps_total=tk["eps_total"], seed=tk["seed"], design=tk["design"], K=K,
                regime=tk.get("regime", ""), kappa=tk.get("kappa", np.nan))
    meths = [(lab, cp, i) for i, (lab, cp) in enumerate(DESIGN_METHODS[tk["design"]])]
    rows = trajectory(ctx, S_cor, c, sg, sched, seeds, meths, oracle=(tk["design"] == "oracle"), cohort=cohort, K=K, c_opt=c_opt, info=info)
    return dict(task=tk, rows=rows, sec=time.time() - t0, pid=os.getpid())


def run_task_cached(tk):
    p = os.path.join(CACHE_DIR, "tasks", task_id(tk) + ".pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    r = run_task(tk)
    pickle.dump(r, open(p, "wb"))
    return r


def worker_init():
    env.lower_priority()


# ------------------------------------------------------------------ scheduler (bounded in-flight, droppable queue)
class Pool:
    def __init__(self, W):
        self.W = W
        self.pool = mp.get_context("spawn").Pool(W, initializer=worker_init)

    def run(self, tasks, drop=lambda tk: False, on_done=None):
        pending, inflight, out, dropped = list(tasks), {}, [], []
        while pending or inflight:
            while pending and len(inflight) < self.W:
                tk = pending.pop(0)
                if drop(tk):
                    dropped.append(tk)
                    continue
                inflight[task_id(tk)] = (tk, self.pool.apply_async(run_task_cached, (tk,)))
            fin = [k for k, (_, a) in inflight.items() if a.ready()]
            if not fin:
                time.sleep(0.5)
                continue
            for k in fin:
                tk, a = inflight.pop(k)
                r = a.get()
                out.append(r)
                if on_done:
                    on_done(r, pending, inflight)
        return out, dropped

    def close(self):
        self.pool.close()
        self.pool.join()


def sort_rows(rows):
    df = pd.DataFrame(rows)
    keys = [k for k in ("stage", "dataset", "regime", "eps_total", "seed", "design", "kappa", "method", "t") if k in df]
    return df.sort_values(keys, kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------ noise design table / frontier
def noise_tables():
    t = time.time()
    rows = []
    for K in [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 60]:
        dual = float(ND.dual_lower_bound(K))
        for nm in ["I", "tree", "nsr", "ar", "opt", "stab0.2"]:
            S, c = get_design(nm, K)
            l1 = np.diag(S, 1)
            rows.append(dict(K=K, design=nm, c=c, mean_lag1=float(l1.mean()), min_lag1=float(l1.min()),
                             opt_dual_lower_bound=dual, proxy_fixed_sigma=float(ND.churn_proxy(S, c, False)),
                             proxy_lifetime=float(ND.churn_proxy(S, c, True)),
                             min_eig=float(np.linalg.eigvalsh(S).min()), max_abs_diag_dev=float(np.abs(np.diag(S) - 1).max())))
    save(rows, "noise_designs_values.csv")
    fr = []
    for K in [5, 10, 30]:
        for (k, c, ml, mn, pf, pl) in ND.frontier(K):
            fr.append(dict(K=K, kappa=k, c=c, mean_lag1=ml, min_lag1=mn, proxy_fixed_sigma=pf, proxy_lifetime=pl))
    save(fr, "stab_frontier.csv")
    SEC["noise_tables"] = time.time() - t
    log(f"noise_designs_values.csv + stab_frontier.csv written ({time.time() - t:.1f}s)")


# ------------------------------------------------------------------ tests 4 and 5
def test4_task(_=None):
    """Block 5 Stage 4, seed 0, eps = 1 per release (not lifetime-matched), OPT-Sigma path, in a worker."""
    ctx = get_ctx("adult")
    K = 10
    sg = mst_pub.sigmas(1.0, ctx["d"])
    S_opt = get_design("opt", K)[0]
    g = np.random.default_rng([180, 0])
    sybils = g.permutation(ctx["n"])[:K]
    sched = [sybils[t:t + 1] for t in range(K)]
    rows = trajectory(ctx, S_opt, get_design("opt", K)[1], sg, sched, Legacy(0, 1, 2), [("OPT-Sigma", True, 3)],
                      metrics_on=False, info=dict(test=4))
    return rows


def sig12(x):
    return f"{float(x):.12g}"


def tests_4_5(pool):
    t = time.time()
    rows = pool.pool.apply_async(test4_task).get()
    b5 = pd.read_csv(os.path.join(ROOT, "results", "campaign_b5", "longhorizon_releases.csv"))
    ref = b5[(b5.eps == 1.0) & (b5.seed == 0) & (b5.method == "OPT-Sigma")].sort_values("t")
    new = pd.DataFrame(rows).sort_values("t")
    # compare at the CSV's precision: write through the same CSV writer, then 12 significant digits
    tmp = os.path.join(CACHE_DIR, "test4_rows.csv")
    new.to_csv(tmp, index=False)
    new_rt = pd.read_csv(tmp)
    upd_eq = [sig12(a) == sig12(b) for a, b in zip(new_rt.update_churn, ref.update_churn)]
    cum_eq = sig12(new_rt[new_rt.t == 10].cum_churn.iloc[0]) == sig12(ref[ref.t == 10].cum_churn.iloc[0])
    t4 = dict(per_release_update_churn_equal=all(upd_eq), n_releases=len(upd_eq), release10_cum_churn_new=float(new_rt[new_rt.t == 10].cum_churn.iloc[0]),
              release10_cum_churn_b5=float(ref[ref.t == 10].cum_churn.iloc[0]), release10_cum_equal=bool(cum_eq),
              max_abs_diff_update=float(np.max(np.abs(new_rt.update_churn.values - ref.update_churn.values))), sec=time.time() - t)
    STATE["test4"] = t4
    log(f"TEST 4 determinism: per-release churn equal {t4['per_release_update_churn_equal']} ({t4['n_releases']} releases), "
        f"release-10 cum {t4['release10_cum_churn_new']!r} vs b5 {t4['release10_cum_churn_b5']!r} equal {cum_eq} ({t4['sec']:.0f}s)")
    if not (t4["per_release_update_churn_equal"] and cum_eq) and not SMOKE:
        raise SystemExit("STOP: test 4 failed (block 5 Stage 4 not reproduced)")
    # test 5: one Stage-A task serially (this process) and in the pool
    t = time.time()
    tk = dict(stage="A", dataset="adult", eps_total=8, seed=0, design="nsr", K=FLAGS["A_K"], per_update=FLAGS["A_per_update"])
    r_ser = run_task(tk)
    r_pool = pool.pool.apply_async(run_task, (tk,)).get()
    tcols = [c for c in pd.DataFrame(r_ser["rows"]).columns if not c.endswith("_sec")]
    a, b = pd.DataFrame(r_ser["rows"])[tcols], pd.DataFrame(r_pool["rows"])[tcols]
    same = a.equals(b)
    STATE["test5"] = dict(identical=bool(same), rows=len(a), cols=len(tcols), serial_pid=r_ser["pid"], pool_pid=r_pool["pid"], sec=time.time() - t)
    log(f"TEST 5 worker invariance: serial vs pool identical {same} ({len(a)} rows x {len(tcols)} non-timing cols; pids {r_ser['pid']} vs {r_pool['pid']})")
    if not same:
        raise SystemExit("STOP: test 5 failed")
    pickle.dump(r_pool, open(os.path.join(CACHE_DIR, "tasks", task_id(tk) + ".pkl"), "wb"))   # reused by Stage A
    TESTS.append(dict(checkpoint="test4", result=json.dumps(t4), returncode=0, sec=t4["sec"]))
    TESTS.append(dict(checkpoint="test5", result=json.dumps(STATE["test5"]), returncode=0, sec=STATE["test5"]["sec"]))


# ------------------------------------------------------------------ forecast model
RATE = {}   # (dataset, K) -> mean seconds per fit-release unit, learned from finished tasks


def task_units(tk):
    R = tk["K"] + 1
    m = len(DESIGN_METHODS[tk["design"]])
    return R * (1 + 0.6 * m)          # one fit + per-method sampling/coupling/metrics per release


def learn(results):
    by = {}
    for r in results:
        tk = r["task"]
        by.setdefault(tk["dataset"], []).append(r["sec"] / task_units(tk))
    for k, v in by.items():
        RATE[k] = float(np.mean(v))


def est_sec(tk):
    if tk["dataset"] in RATE:
        rate = RATE[tk["dataset"]]
    else:
        a = RATE.get("adult", 10.0)
        rate = a * {"bank-marketing": 1.15, "census-income": 5.0}.get(tk["dataset"], 1.0)
    return rate * task_units(tk)


def part2_tasks():
    T = []
    for kap in FLAGS["B_kappa"]:
        for s in FLAGS["B_seeds"]:
            T.append(dict(stage="B", dataset="adult", eps_total=8, seed=s, design=f"stab{kap}", K=FLAGS["A_K"], kappa=kap, per_update=10))
    for s in FLAGS["C_seeds"]:
        for dn in FLAGS["C_designs"]:
            T.append(dict(stage="C", dataset="bank-marketing", eps_total=8, seed=s, design=dn, K=FLAGS["C_K"], per_update=10))
    perD = None
    for reg in FLAGS["D_regimes"]:
        for s in FLAGS["D_seeds"]:
            for dn in ["I", "stab0.2", "oracle"]:
                T.append(dict(stage="D", dataset="adult", eps_total=8, seed=s, design=dn, K=FLAGS["A_K"], regime=reg, per_update=perD))
    return T


def est_E_min():
    if "E_min_est" in STATE:
        return STATE["E_min_est"]
    # probe (before the run): one RDA-1000 MST-PUB fit on ACS = 5.8 s at d = 20, 11.6 s at d = 40 (~0.29 s per attribute).
    # Per (n or d cell, seed): 2 designs x (K+1) fits; seed 1 runs under tracemalloc (x1.5); + 6 min for sampling,
    # coupling, metrics, delta files and E-3.
    R = FLAGS["E_K"] + 1
    cells = [20] * len(FLAGS["E_n"]) + [d for d in FLAGS["E_d"] if d != 20]
    fit_min = sum(2 * R * 0.29 * d * (1 + 1.5) for d in cells) / 60
    return fit_min + 6.0


# ------------------------------------------------------------------ Stage E (serial)
def stage_E(rows_rel, rows_size, rows_delta, rows_cov, rows_stage):
    if not (os.path.exists(acs.ZIP) and os.path.exists(acs.DICT)):
        log("Stage E SKIPPED: ACS files missing")
        STATE["E_skipped"] = "ACS files missing"
        return
    t = time.time()
    X_all, dom, attrs, swaps, meta = acs.load(ACS_CACHE, log=log)
    STATE["acs_load_sec"] = time.time() - t
    allattrs = meta["attrs"]
    H_all, pool = X_all[:acs.H_ROWS], X_all[acs.H_ROWS:]
    log(f"Stage E: ACS adults {X_all.shape[0]}, pool {pool.shape[0]}, swaps {swaps}")
    import psutil
    proc = psutil.Process()
    vm = psutil.virtual_memory()
    E_n = list(FLAGS["E_n"])
    if 2_000_000 in E_n and (pool.shape[0] < 2_000_000 or vm.available < 6 * 2**30):
        E_n.remove(2_000_000)
        STATE["E_2M"] = f"dropped: pool {pool.shape[0]} rows, available RAM {vm.available / 2**30:.1f} GB"
    else:
        STATE["E_2M"] = f"run: pool {pool.shape[0]} rows >= 2M, available RAM {vm.available / 2**30:.1f} GB"
    log(f"Stage E 2M: {STATE['E_2M']}")
    acs_meta = dict(meta, chosen_attrs=attrs, swaps=swaps, H_rows=acs.H_ROWS)
    json.dump(acs_meta, open(os.path.join(OUT, "acs_meta.json"), "w"), indent=1)
    dd = []
    for j, sp in enumerate(dom):
        dd.append(dict(attribute=sp["attr"], kind=sp["kind"], levels=sp["size"], level_labels="|".join(sp["levels"]),
                       na_share=meta["na_share"][sp["attr"]], uncovered_values=meta["uncovered"][sp["attr"]],
                       in_40=sp["attr"] in attrs, position=(attrs.index(sp["attr"]) + 1) if sp["attr"] in attrs else "",
                       spare_used=next((f"replaces {a}" for a, s in swaps if s == sp["attr"]), "")))
    pd.DataFrame(dd).to_csv(os.path.join(OUT, "acs_domain.csv"), index=False)
    idx = [allattrs.index(a) for a in attrs]
    pinc = attrs.index(acs.TARGET_ATTR)
    pinc_bin = [i for i, e in enumerate(acs.CUTS["PINCP"]) if e == acs.TARGET_CUT][0]
    # covariance set-up times
    for K in [5, 10, 30, 60]:
        for nm in ["opt", "stab0.2"]:
            tm = time.perf_counter()
            ND.design(nm, K)
            rows_cov.append(dict(design=nm, K=K, sec=time.perf_counter() - tm))
    save(rows_cov, "cov_setup_times.csv")
    keep_models = {}
    cells = [("E-1", 20, n) for n in E_n] + [("E-2", d, 250_000) for d in FLAGS["E_d"] if d != 20]
    ptime = time.time()
    for ci, (sub, d, n) in enumerate(cells):
        cols = idx[:d]
        sz = np.array([dom[i]["size"] for i in cols])
        H = H_all[:, cols].astype(np.int64)
        spec = mr.Spec(sz)
        tm = time.perf_counter()
        edges = mst_pub.select_tree_public(spec, H)
        tree_sec = time.perf_counter() - tm
        Dfull = pool[:n, cols].astype(np.int64)
        key = deletion.RowKey(sz)
        M = int(sz.sum() + sum(sz[a] * sz[b] for a, b in edges))
        ytst = (H[:, pinc] >= pinc_bin) & (H[:, pinc] != sz[pinc] - 1) if d > pinc else None
        scale = None
        for seed in FLAGS["E_seeds"]:
            traced = seed == 1
            base = CRN(STAGE_CODE["E"], DS_CODE["acs"], FLAGS["E_eps"], seed, n, d)
            per = max(1, int(0.001 * n))
            sched = schedule_uniform(n, FLAGS["E_K"], per, base.deletions())
            R = FLAGS["E_K"] + 1
            if traced:
                tracemalloc.start()
            mem = {}

            def step(name, fn):
                if traced:
                    tracemalloc.reset_peak()
                tm_ = time.perf_counter()
                out_ = fn()
                sec_ = time.perf_counter() - tm_
                if traced:
                    mem[name] = max(mem.get(name, 0), tracemalloc.get_traced_memory()[1])
                return out_, sec_
            # counts
            cnts, full_sec, inc_sec = [], [0.0], [0.0]
            alive = np.ones(n, bool)
            c0, s_ = step("count_full", lambda: acs.workload_counts(Dfull, sz, edges))
            full_sec[0] = s_
            cnts.append(c0)
            for t in range(1, R):
                alive[sched[t - 1]] = False
                Dt = Dfull[alive]
                _, sf = step("count_full", lambda: acs.workload_counts(Dt, sz, edges))
                ci_, si = step("count_incremental", lambda: acs.workload_sub(cnts[-1], Dfull[sched[t - 1]], sz, edges))
                full_sec.append(sf)
                inc_sec.append(si)
                cnts.append(ci_)
            designs = {}
            for dn in ["I", "stab0.2"]:
                S_cor, c = ND.design(dn, FLAGS["E_K"])
                sg = sg_lifetime(FLAGS["E_eps"], c, d)
                paths, nsec = step("noise", lambda: mst_pub.noise_paths(spec, edges, S_cor, sg, base.noise()))
                models, fsec = [], []
                for t in range(R):
                    m_, fs = step("fit", lambda: mst_pub.fit(spec, mst_pub.measurements(spec, cnts[t], paths, t), sg))
                    models.append(m_)
                    fsec.append(fs)
                designs[dn] = (S_cor, c, sg, models, nsec, fsec)
                if seed == 0 and d == 20 and n == 250_000:
                    keep_models[dn] = (models, sg)
            for dn, lab, coupled in [("I", "REGEN", False), ("I", "OURS-1", True), ("stab0.2", "STAB-COUPLE", True)]:
                S_cor, c, sg, models, nsec, fsec = designs[dn]
                S0, s0s = step("sample", lambda: models[0].sample(n, base.s0(0)))
                Scur, lpcur = S0, models[0].logp(S0)
                kS0 = key(S0)
                for t in range(R):
                    stc, cs, ss = {}, 0.0, 0.0
                    if t == 0:
                        Snew, upd, pos, ss = S0, 0.0, 0.0, s0s
                    elif coupled:
                        (Snew, lpn, rep, stc), cs = step("couple", lambda: couple_v2.couple(Scur, lpcur, models[t - 1], models[t], base.couple(0, t)))
                        upd = deletion.churn_and_removed(Scur, Snew, rep, key)[0]
                        lpcur = lpn
                    else:
                        Snew, ss = step("sample", lambda: models[t].sample(n, base.indep(t)))
                        upd = deletion.churn_and_removed(Scur, Snew, None, key)[0]
                    if t:
                        pos = float(np.mean(np.any(Snew != Scur, axis=1)))
                    cum = 1 - deletion.ms_intersection(kS0, key(Snew)) / n

                    def metr():
                        syn = acs.workload_counts(Snew, sz, edges)
                        tv1 = float(np.mean([tv_vec(syn[0][j], cnts[t][0][j]) for j in range(d)]))
                        tv2 = float(np.mean([tv_vec(syn[1][e], cnts[t][1][e]) for e in edges]))
                        acc_ = np.nan
                        if ytst is not None:
                            from sklearn.linear_model import LogisticRegression
                            from dpdel import metrics as mt
                            Str = Snew[:FLAGS["E_tstr_rows"]]
                            ytr = (Str[:, pinc] >= pinc_bin) & (Str[:, pinc] != sz[pinc] - 1)
                            if np.unique(ytr).size > 1:
                                sc = dsm.h_scale(H, sz, pinc)
                                from scipy import sparse
                                Z = mt.onehot(Str, sz, pinc) @ sparse.diags(sc)
                                clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000).fit(Z, ytr)
                                acc_ = float(np.mean(clf.predict(mt.onehot(H, sz, pinc) @ sparse.diags(sc)) == ytst))
                            else:
                                acc_ = float(np.mean(ytst == ytr[0]))
                        return tv1, tv2, acc_
                    (tv1, tv2, tacc), msec = step("metrics", metr)
                    row = dict(sub=sub, n=n, d=d, seed=seed, traced=traced, method=lab, design=dn, t=t, N=n, M=M, c=c, rho_m=sg["rho"],
                               update_churn=upd, positional_churn=pos, cum_churn=cum, tv1=tv1, tv2=tv2, marg_tv=(tv1 + tv2) / 2,
                               tstr_acc=tacc, count_full_sec=full_sec[t], count_incremental_sec=inc_sec[t], noise_sec=nsec / R,
                               fit_sec=fsec[t], sample_sec=ss, couple_sec=cs, metrics_sec=msec, proposals=stc.get("proposals", 0),
                               proposals_per_row=stc.get("proposals", 0) / n, replaced=stc.get("replaced", 0),
                               exhaustions=stc.get("exhaustions", 0), tree_sec=tree_sec, rss_gb=proc.memory_info().rss / 2**30)
                    rows_rel.append(row)
                    if seed == 0 and t:
                        tm = time.perf_counter()
                        full_b = acs.gzip_csv_bytes(Snew)
                        blob, k_ = acs.delta_encode(Scur, Snew)
                        ok = bool(np.array_equal(acs.delta_decode(Scur, blob), Snew))
                        rows_delta.append(dict(sub=sub, n=n, d=d, method=lab, t=t, full_gzip_bytes=len(full_b), delta_gzip_bytes=len(blob),
                                               changed_rows=k_, ratio=len(blob) / len(full_b), roundtrip_ok=ok, sec=time.perf_counter() - tm))
                        if not ok:
                            raise SystemExit("STOP: delta round trip failed")
                    Scur = Snew
            if traced:
                tracemalloc.stop()
                for k_, v_ in mem.items():
                    rows_stage.append(dict(sub=sub, n=n, d=d, seed=seed, stage=k_, peak_traced_bytes=v_, peak_traced_gb=v_ / 2**30))
            rows_stage.append(dict(sub=sub, n=n, d=d, seed=seed, stage="process_peak_wset", peak_traced_bytes=np.nan,
                                   peak_traced_gb=getattr(proc.memory_info(), "peak_wset", np.nan) / 2**30))
            save(rows_rel, "scale_releases.csv")
            save(rows_delta, "delta_sizes.csv")
            save(rows_stage, "scale_memory.csv")
            log(f"  E {sub} n={n} d={d} seed={seed} done ({(time.time() - ptime) / 60:.1f} min into Stage E)")
        if ci == 0:
            STATE["E_first_cell_min"] = (time.time() - ptime) / 60
    # E-3 release size (n = 250k, d = 20, seed 0, E-1's fits)
    if keep_models:
        cols = idx[:20]
        sz = np.array([dom[i]["size"] for i in cols])
        key = deletion.RowKey(sz)
        base = CRN(STAGE_CODE["E"], DS_CODE["acs"], FLAGS["E_eps"], 0, 250_000, 20)
        for N in FLAGS["E_N"]:
            for dn, lab, coupled in [("I", "REGEN", False), ("I", "OURS-1", True), ("stab0.2", "STAB-COUPLE", True)]:
                models, sg = keep_models[dn]
                tm = time.perf_counter()
                S0 = models[0].sample(N, base.s0(0))
                s0s = time.perf_counter() - tm
                Scur, lpcur = S0, models[0].logp(S0)
                for t in range(1, FLAGS["E_K"] + 1):
                    tm = time.perf_counter()
                    if coupled:
                        Snew, lpcur, rep, stc = couple_v2.couple(Scur, lpcur, models[t - 1], models[t], base.couple(0, t))
                        cs, ss = time.perf_counter() - tm, 0.0
                        upd = deletion.churn_and_removed(Scur, Snew, rep, key)[0]
                    else:
                        Snew = models[t].sample(N, base.indep(t))
                        ss, cs, stc = time.perf_counter() - tm, 0.0, {}
                        upd = deletion.churn_and_removed(Scur, Snew, None, key)[0]
                    rows_size.append(dict(N=N, method=lab, t=t, first_sample_sec=s0s, sample_sec=ss, couple_sec=cs, update_churn=upd,
                                          positional_churn=float(np.mean(np.any(Snew != Scur, axis=1))), proposals=stc.get("proposals", 0),
                                          proposals_per_row=stc.get("proposals", 0) / N, replaced=stc.get("replaced", 0)))
                    Scur = Snew
            log(f"  E-3 N={N} done")
        save(rows_size, "release_size.csv")


# ------------------------------------------------------------------ main
def main():
    W = max(1, min(4, (os.cpu_count() or 1) // 1 - 1))
    STATE["workers"] = W
    STATE["threads_per_process"] = 1
    log(f"priority {PRIORITY}; python {sys.version.split()[0]}; smoke={SMOKE}; MST-PUB {b2.ENGINE}-{b2.ITERS}; workers {W} "
        f"(logical cores {os.cpu_count()}, 1 thread per process); conversion accounting.rho_from_eps / eps_from_rho (delta {acc.DELTA:g})")
    noise_tables()
    run_pytest("start (earlier tests + B6 tests 1-3)")
    pool = Pool(W)
    tests_4_5(pool)
    # ---------------- Stage A
    tA = time.time()
    tasksA = []
    for ds in ["adult", "bank-marketing", "census-income"]:
        for e in FLAGS["A_eps"][ds]:
            for s in FLAGS["A_seeds"][ds]:
                for dn in A_DESIGNS:
                    tasksA.append(dict(stage="A", dataset=ds, eps_total=e, seed=s, design=dn, K=FLAGS["A_K"], per_update=FLAGS["A_per_update"]))
    first = [task_id(t) for t in tasksA if t["dataset"] == "adult" and t["eps_total"] == FLAGS["A_eps"]["adult"][0]]
    done_ids, results_A = set(), []
    drop_flags = dict(census_eps2=False)

    def onA(r, pending, inflight):
        results_A.append(r)
        done_ids.add(task_id(r["task"]))
        if len(results_A) % 6 == 0:
            log(f"  Stage A {len(results_A)}/{len(tasksA)} tasks done (last {task_id(r['task'])} {r['sec']:.0f}s)")
        if "A_forecast" not in STATE and all(f in done_ids for f in first):
            learn(results_A)
            rem = [t for t in pending] + [tk for tk, _ in inflight.values()]
            fc = forecast(rem, "after Stage A first block (adult eps_total=2)")
            STATE["A_forecast"] = fc
            apply_ladder(fc, pending)

    resA, dropA = pool.run(tasksA, drop=lambda tk: drop_flags["census_eps2"] and tk["dataset"] == "census-income" and tk["eps_total"] == 2,
                           on_done=onA)
    DROP_REF["flags"] = drop_flags
    rowsA = sort_rows([row for r in resA for row in r["rows"]])
    rowsA.to_csv(os.path.join(OUT, "budget_matched_releases.csv"), index=False)
    SEC["stageA"] = time.time() - tA
    log(f"Stage A done: {len(resA)} tasks ({len(dropA)} dropped), {SEC['stageA'] / 60:.1f} min")
    # ---------------- Stage B
    tB = time.time()
    STATE["B_started"] = True
    tasksB = [t for t in part2_tasks() if t["stage"] == "B"]
    resB, _ = pool.run(tasksB)
    rowsB = sort_rows([row for r in resB for row in r["rows"]])
    rowsB.to_csv(os.path.join(OUT, "stab_check_releases.csv"), index=False)
    SEC["stageB"] = time.time() - tB
    log(f"Stage B done: {len(resB)} tasks, {SEC['stageB'] / 60:.1f} min")
    # ---------------- forecast for Part 2
    learn(resA + resB)
    rem = [t for t in part2_tasks() if t["stage"] in ("C", "D")]
    fc = forecast(rem, "before Part 2")
    STATE["P2_forecast"] = fc
    apply_ladder(fc, None)
    # ---------------- Stage C
    tC = time.time()
    tasksC = [t for t in part2_tasks() if t["stage"] == "C"]
    resC, _ = pool.run(tasksC)
    rowsC = sort_rows([row for r in resC for row in r["rows"]])
    rowsC.to_csv(os.path.join(OUT, "longhorizon30_releases.csv"), index=False)
    SEC["stageC"] = time.time() - tC
    log(f"Stage C done: {len(resC)} tasks, {SEC['stageC'] / 60:.1f} min")
    # ---------------- Stage D
    tD = time.time()
    ctx = get_ctx("adult")
    perD = int(math.floor(0.01 * ctx["n"]))
    j, v, sh = cohort_value(ctx["H"], ctx["sizes"])
    D_ = get_data("adult")
    STATE["cohort"] = dict(attr_index=j, attribute=D_["cols"][j], level=str(D_["levels"][j][v]), level_index=v, h_share=sh,
                           members_in_D=int((ctx["X"][:, j] == v).sum()), per_update=perD)
    log(f"Stage D: per update {perD} deletions; COHORT value {STATE['cohort']}")
    tasksD = [dict(t, per_update=perD) for t in part2_tasks() if t["stage"] == "D"]
    resD, _ = pool.run(tasksD)
    rowsD = sort_rows([row for r in resD for row in r["rows"]])
    rowsD.to_csv(os.path.join(OUT, "regimes_releases.csv"), index=False)
    SEC["stageD"] = time.time() - tD
    log(f"Stage D done: {len(resD)} tasks, {SEC['stageD'] / 60:.1f} min")
    pool.close()
    STATE["triples"] = {nm: [list(map(int, tr)) for tr in get_ctx(nm)["triples"]] for nm in ["adult", "bank-marketing", "census-income"]}
    STATE["triple_names"] = {nm: [[get_data(nm)["cols"][i] for i in tr] for tr in get_ctx(nm)["triples"]] for nm in ["adult", "bank-marketing", "census-income"]}
    STATE["trees"] = {nm: [list(map(int, e)) for e in get_ctx(nm)["edges"]] for nm in ["adult", "bank-marketing", "census-income"]}
    json.dump(STATE["triple_names"], open(os.path.join(OUT, "triples.json"), "w"), indent=1)
    write_meta()
    # ---------------- test 6 + Stage E
    run_pytest("test 6 (before Stage E)", extra=["tests/test_b6.py", "-k", "test6"], envx={"DPDEL_B6_TEST6": "1"})
    tE = time.time()
    rows_rel, rows_size, rows_delta, rows_cov, rows_stage = [], [], [], [], []
    stage_E(rows_rel, rows_size, rows_delta, rows_cov, rows_stage)
    SEC["stageE"] = time.time() - tE
    log(f"Stage E done: {SEC['stageE'] / 60:.1f} min")
    run_pytest("end")
    STATE["total_min"] = (time.time() - T0) / 60
    write_meta()
    log(f"ALL DONE in {STATE['total_min']:.2f} min")


DROP_REF = {}


def forecast(remaining, when):
    el = (time.time() - T0) / 60
    W = STATE["workers"]
    restA = sum(est_sec(t) for t in remaining) / 60 / W
    p2 = 0.0
    if when.startswith("after Stage A"):
        p2 = sum(est_sec(t) for t in part2_tasks()) / 60 / W
    E = est_E_min()
    tot = el + restA + p2 + E
    fc = dict(when=when, elapsed_min=el, remaining_parallel_min=restA + p2, stage_E_min=E, total_min=tot, rates=dict(RATE))
    FORECASTS.append(fc)
    log(f"FORECAST ({when}): elapsed {el:.1f} + queued {restA + p2:.1f} + Stage E {E:.1f} = {tot:.1f} min (target {TARGET:.0f}, cap {CAP:.0f})")
    return fc


def apply_ladder(fc, pendingA):
    tot = fc["total_min"]
    W = STATE["workers"]
    steps = [("1: Stage D with seeds 0-1", lambda: FLAGS.update(D_seeds=[0, 1]), lambda: 9 * est_sec(dict(dataset="adult", K=10, design="I")) / 60 / W),
             ("2: Stage C with seeds 0-1 and without AR-COUPLE", lambda: FLAGS.update(C_seeds=[0, 1], C_designs=["I", "opt", "stab0.2"]),
              lambda: 6 * est_sec(dict(dataset="bank-marketing", K=30, design="opt")) / 60 / W),
             ("3: Stage A census with eps_total = 8 only", None, lambda: 12 * est_sec(dict(dataset="census-income", K=10, design="opt")) / 60 / W),
             ("4: Stage E dimension sweep without d = 30", lambda: FLAGS.update(E_d=[d for d in FLAGS["E_d"] if d != 30]), lambda: 5.0),
             ("5: Stage B with kappa in {0.4, 1.0}", lambda: FLAGS.update(B_kappa=[0.4, 1.0]), lambda: 3 * est_sec(dict(dataset="adult", K=10, design="opt")) / 60 / W)]
    done = {r.split(" (")[0] for r in REDUCTIONS}
    for name, fn, saving in steps:
        if tot <= TARGET:
            break
        if name in done:
            continue
        if name.startswith("3:"):
            if pendingA is None:
                continue
            k = [t for t in pendingA if t["dataset"] == "census-income" and t["eps_total"] == 2]
            if not k:
                continue
            for t in k:
                pendingA.remove(t)
        elif name.startswith("5:") and STATE.get("B_started"):
            continue
        else:
            fn()
        s = saving()
        tot -= s
        REDUCTIONS.append(f"{name} (forecast {fc['total_min']:.1f} min {fc['when']}; saves ~{s:.1f} min -> {tot:.1f})")
        log(f"REDUCTION {REDUCTIONS[-1]}")


def write_meta():
    meta = dict(command="python experiments/run_campaign_b6.py", interpreter=sys.executable, python=sys.version.split()[0], priority=PRIORITY,
                smoke=SMOKE, total_min=STATE.get("total_min", (time.time() - T0) / 60), stage_min={k: v / 60 for k, v in SEC.items()},
                reductions=REDUCTIONS, forecasts=FORECASTS, tests=TESTS, flags=FLAGS, engine=b2.ENGINE, iters=b2.ITERS,
                conversion="dpdel.accounting.rho_from_eps (eps_total -> rho_total) and eps_from_rho (inverse), delta 1e-5",
                state={k: v for k, v in STATE.items()})
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
