"""Pilot v3 tests: real MST log-probabilities, OURS-1 == REGEN, accounting, A-MARG-W, coupling."""
import itertools

import numpy as np
from scipy import stats

from dpdel import accounting_v3 as av
from dpdel import mst_real as mr


def toy_data(sizes, n, seed):
    g = np.random.default_rng(seed)
    X = np.zeros((n, len(sizes)), np.int64)
    X[:, 0] = g.integers(0, sizes[0], n)
    for j in range(1, len(sizes)):
        flip = g.random(n) < 0.35
        X[:, j] = np.where(flip, g.integers(0, sizes[j], n), X[:, j - 1] % sizes[j])
    return X


def all_rows(sizes):
    return np.array(list(itertools.product(*[range(s) for s in sizes])), np.int64)


def fitted(sizes, n=800, eps=4.0, seed=0, iters=150):
    X = toy_data(sizes, n, seed)
    spec = mr.Spec(sizes)
    sg = mr.sigmas(eps, spec.d)
    cnt = spec.counts(X)
    meas = mr.measure_fresh(spec, cnt, sg, np.random.default_rng(seed + 1))
    return X, spec, sg, cnt, meas, mr.fit(spec, meas, sg, iters=iters)


def test_mst_logp_matches_brute_force():
    for sizes in ([3, 3, 3], [2, 3, 2, 3]):
        _, spec, _, _, _, model = fitted(sizes)
        rows = all_rows(sizes)
        joint = np.asarray(model.mbi.datavector(flatten=False), float)
        joint = joint / joint.sum()
        brute = np.log(joint[tuple(rows.T)])
        lp = model.logp(rows)
        assert np.max(np.abs(lp - brute)) < 1e-8
        assert abs(np.exp(lp).sum() - 1) < 1e-10


def test_ours1_equals_regen_same_rng():
    X, spec, sg, cnt, meas, model = fitted([3, 4, 3, 2], n=1500)
    cnt2 = spec.sub(cnt, X[:3])
    m_reg = mr.measure_fresh(spec, cnt2, sg, np.random.default_rng(99))
    m_our = mr.measure_ours(spec, cnt2, meas, sg, 1.0, np.random.default_rng(99))
    assert mr.same_meas(m_reg, m_our)
    f1 = mr.fit(spec, m_reg, sg, iters=120)
    f2 = mr.fit(spec, m_our, sg, iters=120)
    for cl in f1.mbi.cliques:
        assert np.max(np.abs(f1.mbi.marginals[cl].datavector() - f2.mbi.marginals[cl].datavector())) < 1e-8


def test_accounting_closed_forms():
    rho = 0.37
    for lam in (0.1, 0.354, 0.5, 0.9, 1.0):
        phi = 1 - lam
        assert np.isclose(av.table_rho(rho, [1, 1], [0, 1], [1, 0], phi), av.closed_form_del(rho, lam))
        for n in (2, 3, 7, 100):
            r = av.table_rho(rho, [1] * n, [0] + [1] * (n - 1), [1] * n, phi)
            assert np.isclose(r, av.closed_form_rem(rho, lam, n))
    for n in (2, 5, 50):
        assert np.isclose(av.table_rho(rho, [1] * n, [0] + [1] * (n - 1), [1] * n, 0.0), n * rho)
        assert abs(av.closed_form_rem(rho, 1e-9, n) - rho) < 1e-6
        r0 = av.table_rho(rho, [1] * n, [0] + [1] * (n - 1), [1] * n, 1 - 1e-6)
        assert np.isclose(r0, av.closed_form_rem(rho, 1e-6, n), rtol=1e-6) and abs(r0 / rho - 1) < 1e-4
    # lam = 1/2 with persisting tables: both (4/3) rho; regeneration 2 rho for the remaining
    assert np.isclose(av.closed_form_del(rho, 0.5), 4 / 3 * rho)
    assert np.isclose(av.closed_form_rem(rho, 0.5, 2), 4 / 3 * rho)
    # MST split: lam* = 3 - sqrt(7) is the minimax when tables persist
    d = 15
    ls, _ = av.numeric_minimax(lambda l: av.rho_two("OURS", l, d - 1, 1.0, d)[0],
                               lambda l: av.rho_two("OURS", l, d - 1, 1.0, d)[1])
    assert abs(ls - av.lambda_star_persist()) < 1e-4
    # absent table contributes nothing; break in the chain = independent
    assert np.isclose(av.table_rho(rho, [1, 0, 1], [0, 0, 0], [1, 1, 1], 0.5), 2 * rho)


def test_amarg_w_subtract_residual_is_cx():
    X, spec, sg, cnt, meas, _ = fitted([3, 3, 4, 2], n=600)
    x = X[7]
    new = mr.measure_subtract(spec, meas, x[None])
    cmx = spec.sub(cnt, x[None])
    cx = spec.counts(x[None])
    for key, y, s in mr._tables(spec, meas, sg):
        a = y - mr._cnt(cmx, key)
        b = dict((k, yy) for k, yy, _ in mr._tables(spec, new, sg))[key] - mr._cnt(cmx, key)
        assert np.allclose(a - b, mr._cnt(cx, key), atol=1e-9, rtol=0)
    C = np.vstack([x[None], (x[None] + 1) % spec.sizes])
    sc = mr.amarg_w(spec, meas, new, cmx, cmx, C, sg, "SUBTRACT", 0.0)
    assert sc[0] > sc[1]


def test_coupling_keeps_new_marginal():
    sizes = [3, 3, 3]
    X, spec, sg, cnt, meas, old = fitted(sizes, n=900, eps=1.0, seed=3)
    cnt2 = spec.sub(cnt, X[:200])
    m2 = mr.measure_ours(spec, cnt2, meas, sg, 0.5, np.random.default_rng(5))
    new = mr.fit(spec, m2, sg, iters=150)
    g = np.random.default_rng(11)
    S = old.sample(20_000, g)
    S2, lp2, rep = mr.couple(S, old.logp(S), old, new, g)
    rows = all_rows(sizes)
    p = np.exp(new.logp(rows))
    cnts = np.bincount(np.ravel_multi_index(S2.T, sizes), minlength=rows.shape[0])
    assert stats.chisquare(cnts, p / p.sum() * S2.shape[0]).pvalue > 0.01
    assert np.allclose(lp2, new.logp(S2))


def test_indep_model_matches_pgm_fit():
    import mbi
    X, spec, sg, cnt, meas, _ = fitted([4, 3, 5], n=700, eps=1.0, seed=2)
    mus, total = mr.indep_model(meas["y1"], spec.sizes)
    ms = [(None, meas["y1"][j], sg["sig1"], (spec.names[j],)) for j in range(spec.d)]
    m = mbi.FactoredInference(spec.dom, iters=3000).estimate(ms)
    for j in range(spec.d):
        assert np.max(np.abs(m.project((spec.names[j],)).datavector() - mus[j])) < 0.05 * max(1.0, total / 100)
