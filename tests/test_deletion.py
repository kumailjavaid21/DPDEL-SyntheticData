"""Tests 1 (REFRESH moments), 3 (lam=0, no deletion keeps all rows), 4 (COUPLE = TV, P')."""
import numpy as np
from scipy import stats

from dpdel import deletion, synth
from test_synth import enum, tiny_model


def test_refresh_moments():
    rng = np.random.default_rng(0)
    sigma = 3.0
    for lam in (0.05, 0.1, 0.25, 0.5, 1.0):
        Z = rng.standard_normal(1_000_000) * sigma
        Z2 = deletion.refresh(Z, sigma, lam, rng)
        assert abs(Z2.mean()) < 0.01 * sigma
        assert abs(Z2.var() / sigma ** 2 - 1) < 0.01
        assert abs(np.corrcoef(Z, Z2)[0, 1] - (1 - lam)) < 0.01


def test_couple_identity_keeps_all():
    rng = np.random.default_rng(2)
    dom = synth.Domain([4, 3, 5, 2])
    X = np.stack([rng.integers(0, s, 500) for s in dom.sizes], 1)
    st = synth.release(synth.pair_counts(X, dom), dom, 1.0, 5000, rng)
    # lam = 0, no deletion: same noise, same counts -> same model
    cs = st["counts"] + st["Zsel"]
    edges = synth.select_tree(cs, dom)
    assert edges == st["edges"]
    m2 = synth.fit_model(st["cmeas"], edges, dom)
    S2, _, rep, _ = deletion.couple(st["S"], st["lpS"], st["model"], m2, rng, dom.d)
    assert rep.size == 0 and np.array_equal(S2, st["S"])


def test_couple_tv_and_new_distribution():
    dom, m1 = tiny_model(0)
    _, m2 = tiny_model(7)
    G = enum(dom.sizes)
    P1, P2 = np.exp(synth.logp(m1, G)), np.exp(synth.logp(m2, G))
    tv = 0.5 * np.abs(P1 - P2).sum()
    rng = np.random.default_rng(3)
    S = synth.sample(m1, 100_000, rng, dom.d)
    S2, _, rep, _ = deletion.couple(S, synth.logp(m1, S), m1, m2, rng, dom.d)
    assert abs(rep.size / S.shape[0] - tv) < 0.01, (rep.size / S.shape[0], tv)
    key = np.ravel_multi_index(S2.T, dom.sizes)
    gk = np.ravel_multi_index(G.T, dom.sizes)
    obs = np.bincount(key, minlength=int(np.prod(dom.sizes)))[gk]
    assert stats.chisquare(obs, P2 * obs.sum()).pvalue > 0.01


def test_multiset_helpers():
    key = deletion.RowKey([3, 3])
    A = np.array([[0, 0], [0, 0], [1, 2], [2, 2]])
    B = np.array([[0, 0], [1, 2], [1, 1], [2, 1]])
    assert deletion.ms_intersection(key(A), key(B)) == 2
    R = deletion.ms_difference_rows(A, B, key)
    assert sorted(map(tuple, R)) == [(0, 0), (2, 2)]
