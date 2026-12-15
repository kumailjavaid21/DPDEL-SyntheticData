"""Campaign block 2 tests: MST-1000 determinism, fourth dataset, cache regeneration on it."""
import numpy as np

from dpdel import b1, b2, data
from dpdel import mst_real as mr


def test_mst1000_deterministic():
    D = data.load("adult")
    spec = mr.Spec(D["sizes"])
    sg = mr.sigmas(1.0, spec.d)
    meas = mr.measure_fresh(spec, spec.counts(D["X"][:5000]), sg, np.random.default_rng(3))
    a = b2.fit(spec, meas, sg, iters=1000)
    b = b2.fit(spec, meas, sg, iters=1000)
    for cl in a.mbi.cliques:
        assert np.max(np.abs(a.mbi.marginals[cl].datavector() - b.mbi.marginals[cl].datavector())) <= 1e-12


def test_new_dataset_levels_and_rows():
    D = b2.load_b2()
    assert int(D["sizes"].max()) <= 16
    n = D["meta"]["shape"][0]
    assert D["n"] + D["Xtest"].shape[0] == n
    assert D["Xtest"].shape[0] == int(np.ceil(0.2 * n)) and D["n"] == n - int(np.ceil(0.2 * n))
    assert D["X"].shape[1] == D["d"] == D["meta"]["shape"][1] - len(D["dropped"])


def test_cache_regenerates_new_dataset(tmp_path):
    D = b2.load_b2()
    spec = mr.Spec(D["sizes"])
    sg = mr.sigmas(4.0, spec.d)
    c = b1.Cache(str(tmp_path / "c"))
    st, s0, _ = b2.release(spec, spec.counts(D["X"]), sg, D["n"], [9, 1], [9, 2], iters=30)
    c.put("e_base", st, kind="fresh", seed_samp=[9, 2], state_samp=s0)
    new, info = b2.delete(spec, st, D["X"][[4]], "OURS", sg, 0.5, [9, 3], [9, 4], iters=30)
    c.put("e_del", new, kind="coupled", seed_samp=[9, 4], state_samp=info["rng_state_samp"], parent="e_base")
    for rid, S in (("e_base", st["S"]), ("e_del", new["S"])):
        S2, _ = c.regenerate(rid)
        assert b1.rows_sha(S2) == b1.rows_sha(S)
