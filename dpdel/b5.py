"""Campaign block 5: b2.delete with couple_v2 (exhaustion counter). b2.release is used unchanged."""
import time

import numpy as np

from . import b2, couple_v2
from . import mst_real as mr


def delete(spec, st, XB, method, sg, lam, seed_meas, seed_samp, reuse=None, iters=None):
    t0 = time.perf_counter()
    XB = np.atleast_2d(XB)
    cnt2 = spec.sub(st["cnt"], XB)
    N = st["S"].shape[0]
    rm, g = np.random.default_rng(seed_meas), np.random.default_rng(seed_samp)
    gstate = g.bit_generator.state
    stats = dict(exhaustions=0, max_proposals_per_row=0, proposals=0, replaced=N)
    if method in ("REGEN", "AR-IND"):
        meas = mr.measure_fresh(spec, cnt2, sg, rm) if method == "REGEN" else mr.measure_ours(spec, cnt2, st["meas"], sg, lam, rm)
        if reuse is not None:
            assert mr.same_meas(meas, reuse[0])
            model = reuse[1]
        else:
            model = b2.fit(spec, meas, sg, iters=iters)
        S = model.sample(N, g)
        lpS, rep = model.logp(S), None
    else:
        meas = mr.measure_subtract(spec, st["meas"], XB) if method == "SUBTRACT" else mr.measure_ours(spec, cnt2, st["meas"], sg, lam, rm)
        if reuse is not None:
            assert mr.same_meas(meas, reuse[0]), "reuse requires identical measurements"
            model = reuse[1]
        else:
            model = b2.fit(spec, meas, sg, iters=iters)
        S, lpS, rep, stats = couple_v2.couple(st["S"], st["lpS"], st["model"], model, g)
    new = dict(cnt=cnt2, meas=meas, model=model, S=S, lpS=lpS)
    sh = len(set(meas["edges"]) & set(st["meas"]["edges"]))
    stats = dict(stats)
    stats["n_replaced"] = stats.pop("replaced")
    return new, dict(replaced=rep, edges_shared=sh, sec=time.perf_counter() - t0, rng_state_samp=gstate, **stats)
