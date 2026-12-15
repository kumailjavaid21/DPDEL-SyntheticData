"""Extra: the vectorised toy pipeline equals the scalar synthesiser on the same noise."""
import numpy as np

from dpdel import synth, toy


def test_toy_matches_scalar():
    rng = np.random.default_rng(0)
    dom = synth.Domain([3, 3, 3])
    G = toy.GRID
    for _ in range(200):
        csel = rng.normal(5, 30, (3, 3, 3))
        cmeas = rng.normal(5, 20, (3, 3, 3))
        edges = synth.select_tree(csel, dom)
        t = int(np.argmin(toy.mi(csel[None]), axis=1)[0])
        assert tuple(edges) == tuple(toy.TREES[t]), (edges, toy.TREES[t])
        m = synth.fit_model({p: cmeas[i] for i, p in enumerate(toy.PAIRS)}, edges, dom)
        Pj = toy.joint(cmeas[None], np.array([t]))[0]
        assert np.allclose(np.exp(synth.logp(m, G)), Pj, atol=1e-12)
