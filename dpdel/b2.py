"""Campaign block 2 additions (earlier modules untouched): fourth-dataset loader, engine-aware real-MST fit,
release and single/batch deletion (same RNG order as b1), real-data TSTR."""
import contextlib
import io
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import data, metrics
from . import mst_real as mr

ROOT = data.ROOT
ENGINE = "RDA"  # Step 0a decision (engine_decision.json): RDA-1000 qualifies (TV 0.0049 <= MD-1000 0.0156, 1.84x faster)
ITERS = 1000


def load_b2():
    """Fourth dataset, preprocessed exactly as adult (dpdel.data.encode: numeric -> 8 equal-width bins
    (+NA), categorical > 16 levels -> 15 + OTHER), 80/20 stratified split, random_state 0."""
    meta = json.load(open(os.path.join(ROOT, "data", "raw", "datasets_b2.json")))
    key = list(meta)[0]
    m = meta[key]
    p = os.path.join(ROOT, m["file"])
    h = data.sha256_of(p)
    if h != m["sha256"]:
        raise SystemExit(f"STOP: {key} sha256 {h} != {m['sha256']}")
    df = pd.read_csv(p, low_memory=False)
    assert list(df.shape) == m["shape"]
    dropped = []  # no id-like column (max distinct 5266 of 45312; 'date' is a time index, kept)
    target = m["default_target"]
    df = df.drop(columns=dropped)
    X, cols, levels = data.encode(df, target)
    t = cols.index(target)
    idx = np.arange(X.shape[0])
    tr, te = train_test_split(idx, test_size=0.2, stratify=X[:, t], random_state=0)
    return dict(name=key, X=X[np.sort(tr)], Xtest=X[np.sort(te)], cols=cols, levels=levels,
                sizes=np.array([len(l) for l in levels]), target=t, n=len(tr), d=X.shape[1], dropped=dropped,
                shape_raw=list(df.shape), meta={k: v for k, v in m.items()})


def fit(spec, meas, sg, iters=None, engine=None):
    """mst_real.fit with a selectable Private-PGM engine (cold start, zero init, fixed iterations)."""
    ms = [(None, meas["y1"][j], sg["sig1"], (spec.names[j],)) for j in range(spec.d)]
    for a, b in sorted(meas["edges"]):
        ms.append((None, meas["y2"][(a, b)], sg["sig2"], (spec.names[a], spec.names[b])))
    eng = mr.mbi.FactoredInference(spec.dom, iters=ITERS if iters is None else iters)
    with contextlib.redirect_stdout(io.StringIO()):
        m = eng.estimate(ms, engine=ENGINE if engine is None else engine, options={})
    return mr.TreeModel(spec, m)


def release(spec, cnt, sg, N, seed_meas, seed_samp, iters=None):
    meas = mr.measure_fresh(spec, cnt, sg, np.random.default_rng(seed_meas))
    t = time.perf_counter()
    model = fit(spec, meas, sg, iters=iters)
    ft = time.perf_counter() - t
    g = np.random.default_rng(seed_samp)
    st = g.bit_generator.state
    S = model.sample(N, g)
    return dict(cnt=cnt, meas=meas, model=model, S=S, lpS=model.logp(S)), st, ft


def delete(spec, st, XB, method, sg, lam, seed_meas, seed_samp, reuse=None, iters=None):
    """Same code path as b1.delete_batch (RNG order identical), engine-aware fit; reports fit and coupling time."""
    t0 = time.perf_counter()
    XB = np.atleast_2d(XB)
    cnt2 = spec.sub(st["cnt"], XB)
    N = st["S"].shape[0]
    rm = np.random.default_rng(seed_meas)
    g = np.random.default_rng(seed_samp)
    gstate = g.bit_generator.state
    tf = tc = 0.0
    if method == "REGEN":
        meas = mr.measure_fresh(spec, cnt2, sg, rm)
        t1 = time.perf_counter(); model = fit(spec, meas, sg, iters=iters); tf = time.perf_counter() - t1
        t1 = time.perf_counter(); S = model.sample(N, g); lpS = model.logp(S); tc = time.perf_counter() - t1
        rep = None
    else:
        meas = mr.measure_subtract(spec, st["meas"], XB) if method == "SUBTRACT" else \
            mr.measure_ours(spec, cnt2, st["meas"], sg, lam, rm)
        if reuse is not None:
            assert mr.same_meas(meas, reuse[0]), "reuse requires identical measurements"
            model = reuse[1]
        else:
            t1 = time.perf_counter(); model = fit(spec, meas, sg, iters=iters); tf = time.perf_counter() - t1
        t1 = time.perf_counter()
        S, lpS, rep = mr.couple(st["S"], st["lpS"], st["model"], model, g)
        tc = time.perf_counter() - t1
    new = dict(cnt=cnt2, meas=meas, model=model, S=S, lpS=lpS)
    sh = len(set(meas["edges"]) & set(st["meas"]["edges"]))
    return new, dict(replaced=rep, edges_shared=sh, fit_sec=tf, couple_sec=tc, sec=time.perf_counter() - t0,
                     tree_changed=set(meas["edges"]) != set(st["meas"]["edges"]), rng_state_samp=gstate)


def real_tstr(D):
    """Same classifier as metrics.tstr trained on the REAL training split; and the holdout majority rate."""
    y = D["Xtest"][:, D["target"]]
    return metrics.tstr(D["X"], D["Xtest"], D["sizes"], D["target"]), float(np.bincount(y).max() / y.size)
