"""Campaign block 3 tests: PrivBayes log-probabilities, determinism, coupling marginal, SUBTRACT residual, lambda*_PB."""
import itertools

import numpy as np
from scipy import stats

from dpdel import mst_real as mr
from dpdel import privbayes as pb


def toy(sizes=(3, 3, 3), n=900, seed=0):
    g = np.random.default_rng(seed)
    X = np.zeros((n, len(sizes)), np.int64)
    X[:, 0] = g.integers(0, sizes[0], n)
    for j in range(1, len(sizes)):
        flip = g.random(n) < 0.3
        X[:, j] = np.where(flip, g.integers(0, sizes[j], n), X[:, j - 1] % sizes[j])
    return X, np.array(sizes)


def rows(sizes):
    return np.array(list(itertools.product(*[range(s) for s in sizes])), np.int64)


def setup(eps=4.0, seed=1, n=900):
    X, sizes = toy(n=n)
    P = pb.PBData(X, sizes)
    sg = pb.sigmas(eps, len(sizes), n)
    st, _, _ = pb.release(P, sg, n, [seed, 1], [seed, 2])
    return X, sizes, P, sg, st


def test_pb_logp_brute_force():
    X, sizes, P, sg, st = setup()
    R = rows(sizes)
    meas = st["meas"]
    brute = np.zeros(len(R))
    for i, r in enumerate(R):
        p = 1.0
        for attr, par in meas["net"]:
            T = np.maximum(meas["y"][(attr, par)], 0).reshape([sizes[attr]] + [sizes[q] for q in par])
            sl = (slice(None),) + tuple(r[q] for q in par)
            col = T[sl]
            p *= col[r[attr]] / col.sum() if col.sum() > 0 else 1.0 / sizes[attr]
        brute[i] = p
    got = np.exp(st["model"].logp(R))
    assert np.max(np.abs(got - brute)) < 1e-12
    assert abs(got.sum() - 1) < 1e-10


def test_pb_fit_deterministic():
    X, sizes, P, sg, st = setup()
    a, b = pb.fit(sizes, st["meas"]), pb.fit(sizes, st["meas"])
    for ca, cb in zip(a.cond, b.cond):
        assert np.array_equal(ca["cpt"], cb["cpt"])


def test_pb_ours1_coupling_keeps_new_marginal():
    X, sizes, P, sg, _ = setup(eps=1.0, n=900)
    old, _, _ = pb.release(P, sg, 20000, [5, 1], [5, 2])
    reg, info = pb.delete(P, old, X[:150], "REGEN", sg, 1.0, [5, 3], [5, 4])
    our, _ = pb.delete(P, old, X[:150], "OURS", sg, 1.0, [5, 3], [5, 5], reuse=(reg["meas"], reg["model"]), couple_fn=mr.couple)
    R = rows(sizes)
    p = np.exp(reg["model"].logp(R))
    obs = np.bincount(np.ravel_multi_index(our["S"].T, sizes), minlength=len(R))
    pos = p > 0
    assert obs[~pos].sum() == 0
    assert stats.chisquare(obs[pos], p[pos] / p[pos].sum() * obs.sum()).pvalue > 0.01


def test_pb_subtract_residual_is_cx():
    X, sizes, P, sg, st = setup()
    x = X[11]
    new = pb.measure_subtract(P, st["meas"], x[None])
    for key in st["meas"]["net"]:
        a = st["meas"]["y"][key] - P.table_counts(key, x[None])
        b = new["y"][key] - P.table_counts(key, x[None])
        cx = np.zeros(a.size)
        cx[pb.cell_index(sizes, key, x[None])] = 1.0
        assert np.allclose(a - b, cx, atol=1e-9, rtol=0)


def test_lambda_star_pb_equalises():
    for d in (9, 15, 41):
        ls = pb.lambda_star_pb(d)
        rd, rr = pb.rho_two("OURS", ls, d, 1.0, d)
        assert abs(rd - rr) < 1e-6
        assert abs(ls - 0.3706) < 1e-3
