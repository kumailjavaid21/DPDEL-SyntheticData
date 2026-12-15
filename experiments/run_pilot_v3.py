"""dpdel PILOT v3 -- one command: python experiments/run_pilot_v3.py  (outputs -> results/pilot_v3)
Order: tests -> Stage 2 -> Stage 1 (forecast) -> Stages 3, 4, 5 -> report."""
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
from scipy.stats import norm  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from dpdel import accounting_v3 as av  # noqa: E402
from dpdel import aim_real, attacks, data, deletion, metrics, synth, v2  # noqa: E402
from dpdel import mst_real as mr  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.environ.get("DPDEL_OUT") or os.path.join(ROOT, "results", "pilot_v3")
os.makedirs(OUT, exist_ok=True)
SMOKE = os.environ.get("DPDEL_SMOKE") == "1"
TARGET, CAP = 60.0, 90.0
EPS = [1.0, 4.0]
SEEDS = list(range(10))
LSTAR = float(av.lambda_star_persist())
FLAGS = dict(s1_trials=8, s1_lamstar=True, s2_trials=100, s3_seeds=[0, 1, 2, 3, 4], s4_seeds=[0, 1, 2, 3, 4],
             s4_trials=20, s4_real=True, s5_eps=[1.0, 4.0], s5_seeds=[0, 1, 2], s5_trials=4,
             aim_limit=300.0, iters=mr.ITERS, sub_iters=mr.SUB_ITERS)
if SMOKE:
    SEEDS = [0, 1]
    mr.ITERS = 30
    FLAGS.update(s1_trials=2, s2_trials=3, s3_seeds=[0], s4_seeds=[0], s4_trials=2, s4_real=False,
                 aim_limit=20.0, iters=30, sub_iters=10)
REDUCTIONS, TESTS, SEC, NOTES = [], [], {}, []
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:6.2f} min] {m}", flush=True)


def run_tests(tag):
    p = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    last = (p.stdout.strip().splitlines() or ["?"])[-1]
    TESTS.append(dict(checkpoint=tag, result=last, returncode=p.returncode))
    log(f"pytest [{tag}]: {last}")
    if p.returncode:
        print(p.stdout[-3000:])
        raise SystemExit(f"tests failed at {tag}")


def save(rows, fn):
    pd.DataFrame(rows).to_csv(os.path.join(OUT, fn), index=False)


def methods1():
    m = [("REGEN", "REGEN", 1.0), ("SUBTRACT", "SUBTRACT", 0.0), ("OURS-1", "OURS", 1.0), ("OURS-0.5", "OURS", 0.5)]
    if FLAGS["s1_lamstar"]:
        m.append(("OURS-lam*", "OURS", LSTAR))
    return m


METHODS2 = [("REGEN", "REGEN", 1.0), ("SUBTRACT", "SUBTRACT", 0.0), ("OURS-1", "OURS", 1.0),
            ("OURS-0.5", "OURS", 0.5), ("OURS-lam*", "OURS", LSTAR)]


def acct(kind, lam, s_shared, rho, d):
    rd, rr = av.rho_two(kind, lam, s_shared, rho, d)
    wd, wr = av.rho_two_worst(kind, lam, rho, d)
    return dict(rho_del=rd, rho_rem=rr, rho_del_worst=wd, rho_rem_worst=wr, eps_del=av.eps(rd),
                eps_rem=av.eps(rr), eps_del_worst=av.eps(wd), eps_rem_worst=av.eps(wr))


def ceiling(rho):
    return 1.0 if not np.isfinite(rho) else float(norm.cdf(np.sqrt(rho / 2)))


def decoys_member(rng, n, excl, m=5):  # A-SYN decoys exactly as v2
    excl = np.unique(excl)
    pool = rng.choice(n, m + excl.size + 8, replace=False)
    return pool[~np.isin(pool, excl)][:m]


# ------------------------------------------------------------------ Stage 2: attack audit
def stage2(DATA, rows, acc_rows):
    for di, name in enumerate(["adult", "bank-marketing"]):
        D = DATA[name]
        spec = mr.Spec(D["sizes"])
        cnt = spec.counts(D["X"])
        X, Xt, n, d = D["X"], D["Xtest"], D["n"], D["d"]
        for eps in EPS:
            sg = mr.sigmas(eps, d)
            for seed in SEEDS:
                for t in range(FLAGS["s2_trials"]):
                    old = mr.measure_fresh(spec, cnt, sg, np.random.default_rng([seed, di, int(eps), 20, t]))
                    g = np.random.default_rng([seed, di, int(eps), 21, t])
                    ix, ir = g.choice(n, 2, replace=False)
                    x, r = X[ix], X[ir]
                    c_mx = spec.sub(cnt, x[None])
                    c_mr = spec.sub(cnt, r[None])
                    c2_mr = spec.sub(c_mx, r[None])
                    for mi, (lab, kind, lam) in enumerate(METHODS2):
                        rng = np.random.default_rng([seed, di, int(eps), 22, t, mi])
                        if kind == "REGEN":
                            new = mr.measure_fresh(spec, c_mx, sg, rng)
                        elif kind == "SUBTRACT":
                            new = mr.measure_subtract(spec, old, x[None])
                        else:
                            new = mr.measure_ours(spec, c_mx, old, sg, lam, rng)
                        eu = set(old["edges"]) | set(new["edges"])
                        gd = np.random.default_rng([seed, di, int(eps), 23, t, mi])
                        dx, ovx = mr.min_overlap_decoys(spec, x, Xt, eu, gd)
                        dr, ovr = mr.min_overlap_decoys(spec, r, Xt, eu, gd)
                        sw = mr.amarg_w(spec, old, new, c_mx, c_mx, np.vstack([x[None], Xt[dx]]), sg, kind, lam)
                        s1, s2 = mr.arem(spec, old, new, c_mr, c2_mr, np.vstack([r[None], Xt[dr]]), sg, kind, lam)
                        sh = len(set(old["edges"]) & set(new["edges"]))
                        a = acct(kind, lam, sh, sg["rho"], d)
                        rows.append(dict(dataset=name, eps=eps, seed=seed, trial=t, method=lab, lam=lam,
                                         edges_shared=sh, frac_edges_shared=sh / (d - 1),
                                         pick_marg_w=attacks.pick_rate(sw), pick_rem1=attacks.pick_rate(s1),
                                         pick_rem2=attacks.pick_rate(s2), ceil_marg_w=ceiling(a["rho_del"]),
                                         ceil_rem1=ceiling(sg["rho"]), ceil_rem2=ceiling(a["rho_rem"]),
                                         overlap_x=ovx, overlap_r=ovr, **a))
                        acc_rows.append(dict(stage=2, dataset=name, eps=eps, seed=seed, trial=t, method=lab,
                                             lam=lam, edges_shared=sh, rho=sg["rho"], **a))
            log(f"  stage2 {name} eps={eps:g} done")


# ------------------------------------------------------------------ Stage 1: real MST grid
def stage1_cell(di, name, D, eps, seeds, rows, acc_rows, on_seed=None):
    spec = mr.Spec(D["sizes"])
    cnt = spec.counts(D["X"])
    dom = synth.Domain(D["sizes"])
    pc = synth.pair_counts(D["X"], dom)
    key = deletion.RowKey(D["sizes"])
    X, n, d = D["X"], D["n"], D["d"]
    sg = mr.sigmas(eps, d)
    for seed in seeds:
        ts = time.time()
        b = [seed, di, int(eps)]
        st = mr.release(spec, cnt, sg, n, np.random.default_rng(b + [0]), np.random.default_rng(b + [1]))
        freqs = attacks.marg_freqs(st["S"], D["sizes"])
        xs = np.random.default_rng(b + [2]).choice(n, FLAGS["s1_trials"], replace=False)
        for t, xi in enumerate(xs):
            x = X[xi]
            C = np.vstack([x[None], X[decoys_member(np.random.default_rng(b + [3, t]), n, [xi])]])
            c_real2 = synth.remove_record(pc, x, dom)
            regen = None
            for mi, (lab, kind, lam) in enumerate(methods1()):
                ms_seed = b + [4, t, 0] if lab in ("REGEN", "OURS-1") else b + [4, t, mi]
                reuse = (regen["meas"], regen["model"]) if lab == "OURS-1" else None
                new, info = mr.delete(spec, st, x[None], kind, sg, lam, np.random.default_rng(ms_seed),
                                      np.random.default_rng(b + [5, t, mi]), reuse=reuse)
                if lab == "REGEN":
                    regen = new
                cm, R = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                p1, p2 = attacks.scores(R, freqs, C)
                a = acct(kind, lam, info["edges_shared"], sg["rho"], d)
                r = dict(dataset=name, eps=eps, seed=seed, trial=t, method=lab, lam=lam,
                         churn_multiset=cm, churn_aligned=float(np.mean(np.any(new["S"] != st["S"], axis=1))),
                         n_replaced=(info["replaced"].size if info["replaced"] is not None else n),
                         edges_shared=info["edges_shared"], frac_edges_shared=info["edges_shared"] / (d - 1),
                         tree_changed=bool(info["tree_changed"]), pick_syn1=attacks.pick_rate(p1),
                         pick_syn2=attacks.pick_rate(p2), ms=info["ms"], marg_tv=np.nan, tstr_acc=np.nan, **a)
                if lab != "SUBTRACT":
                    r["marg_tv"] = metrics.pairwise_tv(new["S"], c_real2, dom)
                    r["tstr_acc"] = metrics.tstr(new["S"], D["Xtest"], D["sizes"], D["target"])
                rows.append(r)
                acc_rows.append(dict(stage=1, dataset=name, eps=eps, seed=seed, trial=t, method=lab, lam=lam,
                                     edges_shared=info["edges_shared"], rho=sg["rho"], **a))
        log(f"  stage1 {name} eps={eps:g} seed={seed}: {time.time() - ts:.0f}s")
        if on_seed:
            on_seed(time.time() - ts)


# ------------------------------------------------------------------ Stage 3: streams (MST-Gauss)
STRATS = [("(i) 100 singles lam=1", "C", 1.0, 1), ("(ii) 100 singles lam=0.1", "C", 0.1, 1),
          ("(iii) 10x10 lam=1", "C", 1.0, 10), ("(iv) 10x10 lam=0.28", "C", 0.28, 10),
          ("(v) 1x100 lam=1", "C", 1.0, 100), ("(vi) REGEN per request", "REGEN", 1.0, 1)]


def stage3(D, rows, srows):
    dom = synth.Domain(D["sizes"])
    key = deletion.RowKey(D["sizes"])
    counts = synth.pair_counts(D["X"], dom)
    n, X, d = D["n"], D["X"], D["d"]
    for eps in EPS:
        for seed in FLAGS["s3_seeds"]:
            st0 = v2.release_v2(counts, dom, eps, n, np.random.default_rng([seed, int(eps), 30]))
            k0 = key(st0["S"])
            req = np.random.default_rng([seed, int(eps), 31]).choice(n, 100, replace=False)
            sg = st0["sg"]
            for si, (lab, kind, lam, bs) in enumerate(STRATS):
                st, hist, uc = st0, [set(synth.edge_pair(e) for e in st0["edges"])], []
                for u in range(0, 100, bs):
                    B = req[u:u + bs]
                    new, info = v2.delete_v2(st, X[B], kind, dom, np.random.default_rng([seed, int(eps), 32, si, u]),
                                             lam, lam)
                    cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                    uc.append(cm)
                    hist.append(set(synth.edge_pair(e) for e in new["edges"]))
                    cum = 1 - deletion.ms_intersection(k0, key(new["S"])) / n
                    rows.append(dict(dataset="adult", eps=eps, seed=seed, strategy=lab, update=len(uc),
                                     requests_done=u + len(B), update_churn_multiset=cm, cum_churn_vs_original=cum,
                                     tree_changed=bool(info["tree_changed"]), ms=info["ms"]))
                    st = new
                nrel = len(hist)
                args = (sg["rho_sel"], sg["rho_meas"], d, sg["P"])
                rem = av.stream_rho(kind, lam, hist, *args)
                remw = av.stream_worst(kind, lam, nrel, *args)
                dels = [av.stream_rho(kind, lam, hist, *args, j_del=j) for j in range(1, nrel)]
                delw = [av.stream_worst(kind, lam, nrel, *args, j_del=j) for j in range(1, nrel)]
                srows.append(dict(dataset="adult", eps=eps, seed=seed, strategy=lab, lam=lam, batch=bs,
                                  updates=nrel - 1, cum_churn=cum, mean_update_churn=float(np.mean(uc)),
                                  rho_rem=rem, rho_rem_worst=remw, rho_del_max=max(dels), rho_del_worst=max(delw),
                                  eps_rem=av.eps(rem), eps_rem_worst=av.eps(remw), eps_del_max=av.eps(max(dels)),
                                  eps_del_worst=av.eps(max(delw)), rho_release=sg["rho"]))
                log(f"  stage3 eps={eps:g} seed={seed} {lab}: cum churn {cum:.3f}, eps rem {av.eps(rem):.2f} "
                    f"(worst {av.eps(remw):.2f}), eps del {av.eps(max(dels)):.2f} (worst {av.eps(max(delw)):.2f})")


# ------------------------------------------------------------------ Stage 4: large table
def load_large():
    meta = json.load(open(os.path.join(ROOT, "data", "raw", "datasets_v3.json")))
    keyn = list(meta)[0]
    m = meta[keyn]
    p = os.path.join(ROOT, m["file"])
    h = data.sha256_of(p)
    if h != m["sha256"]:
        raise SystemExit(f"STOP: {keyn} sha256 {h} != {m['sha256']}")
    df = pd.read_csv(p, low_memory=False)
    assert list(df.shape) == m["shape"]
    dropped = {"census-income": ["V25"], "covertype": []}[keyn]  # V25 = instance weight (123k distinct)
    target = {"census-income": "V42", "covertype": df.columns[-1]}[keyn]
    df = df.drop(columns=dropped)
    Xa, cols, levels = data.encode(df, target)
    t = cols.index(target)
    idx = np.arange(Xa.shape[0])
    tr, te = train_test_split(idx, test_size=0.2, stratify=Xa[:, t], random_state=0)
    sizes = np.array([len(l) for l in levels])
    return dict(name=keyn, X=Xa[np.sort(tr)], Xtest=Xa[np.sort(te)], sizes=sizes, target=t, n=len(tr),
                d=Xa.shape[1], dropped=dropped, meta={k: v for k, v in m.items() if k != "columns"})


def stage4(L, rows):
    key = deletion.RowKey(L["sizes"])
    dom = synth.Domain(L["sizes"])
    counts = synth.pair_counts(L["X"], dom)
    n = L["n"]
    for eps in EPS:
        for seed in FLAGS["s4_seeds"]:
            g = np.random.default_rng([seed, int(eps), 40])
            st = v2.release_v2(counts, dom, eps, n, np.random.default_rng([seed, int(eps), 41]))
            for t, xi in enumerate(g.choice(n, FLAGS["s4_trials"], replace=False)):
                for mi, (lab, kind) in enumerate((("REGEN", "REGEN"), ("OURS-1", "C"))):
                    new, info = v2.delete_v2(st, L["X"][xi:xi + 1], kind, dom,
                                             np.random.default_rng([seed, int(eps), 42, t, mi]), 1.0, 1.0)
                    cm, _ = deletion.churn_and_removed(st["S"], new["S"], info["replaced"], key)
                    rows.append(dict(dataset=L["name"], synth="MST-Gauss", eps=eps, n=n, d=L["d"], seed=seed,
                                     trial=t, method=lab, churn_multiset=cm,
                                     tree_changed=bool(info["tree_changed"]), ms=info["ms"]))
            log(f"  stage4 {L['name']} eps={eps:g} seed={seed} done")


# ------------------------------------------------------------------ Stage 5: AIM
def stage5(D, rows):
    spec = mr.Spec(D["sizes"])
    X, n = D["X"], D["n"]
    rho4 = data_rho = None
    del data_rho
    rho4 = mr.sigmas(4.0, spec.d)["rho"]
    log(f"  stage5: timing one AIM run (adult, eps=4, limit {FLAGS['aim_limit']:.0f}s)")
    res, info = aim_real.run(spec, X, rho4, np.random.default_rng([0, 50]), time_limit=FLAGS["aim_limit"], log=log)
    timing = dict(**info, eps=4.0)
    log(f"  stage5 timing: {info}")
    if res is None or info["sec"] > 300:
        return dict(status="NOT RUN", timing=timing)
    key = deletion.RowKey(D["sizes"])
    freqs_cache = {}
    for eps in FLAGS["s5_eps"]:
        rho = mr.sigmas(eps, spec.d)["rho"]
        for seed in FLAGS["s5_seeds"]:
            base, _ = aim_real.run(spec, X, rho, np.random.default_rng([seed, int(eps), 51]))
            S = base["model"].sample(n, np.random.default_rng([seed, int(eps), 52]))
            st = dict(S=S, lpS=base["model"].logp(S), model=base["model"])
            freqs = attacks.marg_freqs(S, D["sizes"])
            xs = np.random.default_rng([seed, int(eps), 53]).choice(n, FLAGS["s5_trials"], replace=False)
            for t, xi in enumerate(xs):
                x = X[xi]
                Xm = np.delete(X, xi, axis=0)
                C = np.vstack([x[None], X[decoys_member(np.random.default_rng([seed, int(eps), 54, t]), n, [xi])]])
                fresh, _ = aim_real.run(spec, Xm, rho, np.random.default_rng([seed, int(eps), 55, t]))
                out = {}
                S_r = fresh["model"].sample(n, np.random.default_rng([seed, int(eps), 56, t]))
                out["REGEN"] = (S_r, None)
                S_o, _, rep_o = mr.couple(st["S"], st["lpS"], st["model"], fresh["model"],
                                          np.random.default_rng([seed, int(eps), 57, t]))
                out["OURS-1"] = (S_o, rep_o)
                ms_ = []
                for Q, y, s, cl in base["meas"]:
                    idx = [spec.names.index(a) for a in cl]
                    cx = np.zeros(y.size)
                    cx[np.ravel_multi_index(tuple(x[j] for j in idx), [spec.sizes[j] for j in idx])] = 1.0
                    ms_.append((Q, y - cx, s, cl))
                eng = mbi_eng = mr.mbi.FactoredInference(spec.dom, iters=1000, warm_start=True)
                eng.model = base["model"].mbi
                msub = mr.TreeModel(spec, mbi_eng.estimate(ms_))
                S_s, _, rep_s = mr.couple(st["S"], st["lpS"], st["model"], msub,
                                          np.random.default_rng([seed, int(eps), 58, t]))
                out["SUBTRACT"] = (S_s, rep_s)
                for lab, (Sn, rep) in out.items():
                    cm, R = deletion.churn_and_removed(st["S"], Sn, rep, key)
                    p1, p2 = attacks.scores(R, freqs, C)
                    rows.append(dict(dataset="adult", eps=eps, seed=seed, trial=t, method=lab, churn_multiset=cm,
                                     pick_syn1=attacks.pick_rate(p1), pick_syn2=attacks.pick_rate(p2)))
            log(f"  stage5 eps={eps:g} seed={seed} done")
    return dict(status="RUN", timing=timing)


# ------------------------------------------------------------------ main
def main():
    log(f"priority {PRIORITY}; python {sys.version.split()[0]}; smoke={SMOKE}; PGM commit {mr.PGM_COMMIT[:10]}; "
        f"MST iters {mr.ITERS} (all fits cold)")
    ls_num, _ = av.numeric_minimax(lambda l: av.rho_two("OURS", l, 14, 1.0, 15)[0],
                                   lambda l: av.rho_two("OURS", l, 14, 1.0, 15)[1])
    lg_num, _ = av.numeric_minimax(lambda l: av.rho_two_worst("OURS", l, 1.0, 15)[0],
                                   lambda l: av.rho_two_worst("OURS", l, 1.0, 15)[1])
    log(f"lambda* (tables persist) = 3 - sqrt(7) = {LSTAR:.6f}; numeric minimax {ls_num:.6f}")
    log(f"lambda (guaranteed worst cases) = (4 - sqrt(10))/3 = {av.lambda_star_guaranteed():.6f}; numeric {lg_num:.6f}")
    NOTES.append(dict(lambda_star=LSTAR, lambda_star_numeric=ls_num, lambda_guaranteed=av.lambda_star_guaranteed(),
                      lambda_guaranteed_numeric=lg_num))
    reg = data.registry()
    DATA = {nm: data.load(nm) for nm in ["adult", "bank-marketing"]}
    for nm, D in DATA.items():
        log(f"{nm}: n={D['n']} d={D['d']} sha256 OK ({reg[nm]['sha256'][:12]})")
    run_tests("start")

    # Stage 2
    t = time.time()
    rows2, acc_rows = [], []
    stage2(DATA, rows2, acc_rows)
    save(rows2, "attacks.csv")
    SEC["stage2"] = time.time() - t
    run_tests("after-stage2")

    # Stage 1
    t = time.time()
    rows1 = []
    cells = [(0, "adult", 1.0), (0, "adult", 4.0), (1, "bank-marketing", 1.0), (1, "bank-marketing", 4.0)]
    state = dict(first=None, forecast_done=False)

    def forecast(seed_sec):
        nm = len(methods1())
        scale = (1 + FLAGS["s1_trials"] * (nm - 1)) / (1 + 8 * (5 - 1))
        per_seed = state["first"] * scale
        rem_seeds = 4 * len(SEEDS) - state["seeds_done"]
        s1 = rem_seeds * per_seed * 1.1  # bank: d = 17 vs 15
        s3 = 4.0 * 60 * len(FLAGS["s3_seeds"]) / 5
        s4 = 5.0 * 60 + (35.0 * 60 if FLAGS["s4_real"] else 0.0)
        s5 = FLAGS["aim_limit"] + 30
        return (time.time() - T0 + s1 + s3 + s4 + s5 + 90) / 60

    def on_seed(sec):
        state["seeds_done"] = state.get("seeds_done", 0) + 1
        if state["first"] is None:
            state["first"] = sec
            fc = forecast(sec)
            log(f"FORECAST (after first seed of first Stage-1 cell) total = {fc:.1f} min (target {TARGET}, cap {CAP})")
            ladder = [("1: Stage 5 at eps=4 only, 2 seeds", lambda: FLAGS.update(s5_eps=[4.0], s5_seeds=[0, 1])),
                      ("2: Stage 4 real-MST part dropped", lambda: FLAGS.update(s4_real=False)),
                      ("3: Stage 1 with 6 trials per seed", lambda: FLAGS.update(s1_trials=6)),
                      ("4: Stage 2 with 60 trials per seed", None),
                      ("5: OURS-lam* dropped from Stage 1", lambda: FLAGS.update(s1_lamstar=False))]
            for lab, fn in ladder:
                if fc <= TARGET:
                    break
                if fn is None:
                    REDUCTIONS.append(f"{lab}: not applicable (Stage 2 already complete with 100 trials)")
                    log(f"REDUCTION {lab}: not applicable, Stage 2 already ran")
                    continue
                fn()
                REDUCTIONS.append(f"{lab} (forecast {fc:.1f} min before)")
                fc = forecast(sec)
                log(f"REDUCTION {lab} -> forecast {fc:.1f} min")

    for ci, (di, nm, eps) in enumerate(cells):
        stage1_cell(di, nm, DATA[nm], eps, SEEDS, rows1, acc_rows, on_seed=on_seed)
        save(rows1, "runs_mst.csv")
        if ci == 0:
            log(f"FORECAST check after first full cell: elapsed {(time.time() - T0) / 60:.1f} min, "
                f"projected {forecast(0):.1f} min")
    SEC["stage1"] = time.time() - t
    save(acc_rows, "accounting.csv")
    run_tests("after-stage1")

    # Stage 3
    t = time.time()
    rows3, srows = [], []
    stage3(DATA["adult"], rows3, srows)
    save(rows3, "stream_updates.csv")
    save(srows, "stream.csv")
    SEC["stage3"] = time.time() - t
    run_tests("after-stage3")

    # Stage 4
    t = time.time()
    L = load_large()
    log(f"stage4 data {L['name']}: n_train={L['n']} d={L['d']} dropped {L['dropped']} sizes max {L['sizes'].max()}")
    rows4 = []
    stage4(L, rows4)
    if FLAGS["s4_real"]:
        NOTES.append("Stage 4 real-MST part was allowed by the forecast but is not implemented in this run")
    save(rows4, "regime_large.csv")
    SEC["stage4"] = time.time() - t
    run_tests("after-stage4")

    # Stage 5
    t = time.time()
    rows5 = []
    s5 = stage5(DATA["adult"], rows5)
    if rows5:
        save(rows5, "aim.csv")
    SEC["stage5"] = time.time() - t
    run_tests("after-stage5")

    total = (time.time() - T0) / 60
    meta = dict(command="python experiments/run_pilot_v3.py", interpreter=sys.executable,
                python=sys.version.split()[0], priority=PRIORITY, smoke=SMOKE, total_min=total,
                stage_min={k: v / 60 for k, v in SEC.items()}, reductions=REDUCTIONS, tests=TESTS, flags=FLAGS,
                seeds=SEEDS, lambda_star=LSTAR, notes=NOTES, stage5=s5, large=dict(name=L["name"], n=L["n"], d=L["d"],
                dropped=L["dropped"], meta=L["meta"]), pgm_commit=mr.PGM_COMMIT, datasets=reg)
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=2, default=str)
    log(f"ALL DONE in {total:.2f} min")


if __name__ == "__main__":
    main()
