"""Tests 2 (eps <-> rho) and 5 (ancestral sampling reproduces P_theta)."""
import numpy as np
from scipy import stats

from dpdel import accounting as acc
from dpdel import synth


def test_eps_rho_roundtrip():
    for e in [0.1, 0.5, 1, 4, 10]:
        assert abs(acc.eps_from_rho(acc.rho_from_eps(e)) - e) < 1e-9
    for r in [1e-4, 0.01, 0.3, 2.0]:
        assert abs(acc.rho_from_eps(acc.eps_from_rho(r)) - r) < 1e-9


def tiny_model(seed=0, sizes=(2, 3, 2, 3)):
    rng = np.random.default_rng(seed)
    dom = synth.Domain(sizes)
    X = np.stack([rng.integers(0, s, 300) for s in sizes], 1)
    st = synth.release(synth.pair_counts(X, dom), dom, 4.0, 10, rng)
    return dom, st["model"]


def enum(sizes):
    return np.array(np.meshgrid(*[np.arange(s) for s in sizes], indexing="ij")).reshape(len(sizes), -1).T


def test_ancestral_sampling_matches_ptheta():
    dom, m = tiny_model()
    G = enum(dom.sizes)
    P = np.exp(synth.logp(m, G))
    assert abs(P.sum() - 1) < 1e-10
    rng = np.random.default_rng(1)
    S = synth.sample(m, 200_000, rng, dom.d)
    key = np.ravel_multi_index(S.T, dom.sizes)
    gk = np.ravel_multi_index(G.T, dom.sizes)
    obs = np.bincount(key, minlength=int(np.prod(dom.sizes)))[gk]
    p = stats.chisquare(obs, P * obs.sum()).pvalue
    assert p > 0.01, p
