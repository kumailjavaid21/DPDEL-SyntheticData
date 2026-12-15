"""Campaign block 1 tests: cache regeneration, real-MST BATCH k=1, A-DROP sanity, ceilings."""
import numpy as np
import pytest

from dpdel import b1, data, deletion, synth, v2
from dpdel import mst_real as mr

SCR = None


@pytest.fixture(scope="module")
def adult():
    return data.load("adult")


def test_cache_regenerates_rows_exactly(adult, tmp_path):
    c = b1.Cache(str(tmp_path / "cache"))
    X = adult["X"]
    spec = mr.Spec(adult["sizes"])
    sg = mr.sigmas(1.0, spec.d)
    cnt = spec.counts(X)
    st, s0 = b1.release(spec, cnt, sg, X.shape[0], [1, 2], [1, 3], iters=20)
    c.put("a_base", st, kind="fresh", seed_samp=[1, 3], state_samp=s0)
    new, info = b1.delete_batch(spec, st, X[[5, 9, 11]], "OURS", sg, 0.5, [1, 4], [1, 5], iters=20)
    c.put("a_del", new, kind="coupled", seed_samp=[1, 5], state_samp=info["rng_state_samp"], parent="a_base",
          deleted=[5, 9, 11])
    for rid, S in (("a_base", st["S"]), ("a_del", new["S"])):
        S2, _ = c.regenerate(rid)
        assert b1.rows_sha(S2) == b1.rows_sha(S) == c.get(rid)["rows_sha256"]
    L = b1.load_large()
    specL = mr.Spec(L["sizes"])
    sgL = mr.sigmas(4.0, specL.d)
    stL, sL = b1.release(specL, specL.counts(L["X"]), sgL, L["n"], [7, 1], [7, 2], iters=10)
    c.put("c_base", stL, kind="fresh", seed_samp=[7, 2], state_samp=sL)
    S2, _ = c.regenerate("c_base")
    assert b1.rows_sha(S2) == b1.rows_sha(stL["S"])


def test_batch_k1_equals_single_path(adult):
    X = adult["X"][:4000]
    spec = mr.Spec(adult["sizes"])
    sg = mr.sigmas(4.0, spec.d)
    cnt = spec.counts(X)
    old_i, mr.ITERS = mr.ITERS, 25
    try:
        st, _ = b1.release(spec, cnt, sg, X.shape[0], [3, 1], [3, 2])
        for meth, lam in (("OURS", 0.5), ("REGEN", 1.0), ("SUBTRACT", 0.0)):
            a, _ = b1.delete_batch(spec, st, X[[17]], meth, sg, lam, [3, 3], [3, 4])
            b, _ = mr.delete(spec, st, X[17][None], meth, sg, lam, np.random.default_rng([3, 3]),
                             np.random.default_rng([3, 4]))
            assert np.array_equal(a["S"], b["S"])
            assert mr.same_meas(a["meas"], b["meas"])
    finally:
        mr.ITERS = old_i


def test_adrop_sanity_mst_gauss(adult):
    X, Xt = adult["X"], adult["Xtest"]
    dom = synth.Domain(adult["sizes"])
    spec = mr.Spec(adult["sizes"])
    key = deletion.RowKey(adult["sizes"])
    counts = synth.pair_counts(X, dom)
    picks = {"SUBTRACT": [], "REGEN": []}
    spec_picks = {"SUBTRACT": [], "REGEN": []}
    for t in range(30):
        st = v2.release_v2(counts, dom, 4.0, X.shape[0], np.random.default_rng([t, 0]))
        x = X[np.random.default_rng([t, 1]).integers(X.shape[0])]
        C = np.vstack([x[None], Xt[b1.exch_decoys(np.random.default_rng([t, 2]), Xt.shape[0])]])
        edges = [synth.edge_pair(e) for e in st["edges"]]
        for lab, kind, lam in (("SUBTRACT", "C", 0.0), ("REGEN", "REGEN", 1.0)):
            new, info = v2.delete_v2(st, x[None], kind, dom, np.random.default_rng([t, 3, len(lab)]), lam, lam)
            drop = st["S"][info["replaced"]] if info["replaced"] is not None else \
                deletion.ms_difference_rows(st["S"], new["S"], key)
            picks[lab].append(b1.pick_rates(b1.adrop_prior_scores(spec, drop, st["S"], edges, C), 1)[0])
            spec_picks[lab].append(b1.pick_rates(b1.adrop_scores(spec, drop, st["S"], edges, C), 1)[0])
    # primary A-DROP-P (PI-approved variant): the pre-registered bars
    assert np.mean(picks["SUBTRACT"]) >= 0.9, np.mean(picks["SUBTRACT"])
    assert abs(np.mean(picks["REGEN"]) - 0.5) <= 0.1, np.mean(picks["REGEN"])
    # specified A-DROP: null calibration only (its SUBTRACT power is ~0.76 here; reported, not asserted)
    assert abs(np.mean(spec_picks["REGEN"]) - 0.5) <= 0.1, np.mean(spec_picks["REGEN"])
    print("A-DROP spec SUBTRACT", np.mean(spec_picks["SUBTRACT"]), "REGEN", np.mean(spec_picks["REGEN"]),
          "| A-DROP-P SUBTRACT", np.mean(picks["SUBTRACT"]), "REGEN", np.mean(picks["REGEN"]))


def test_ceilings():
    assert b1.ceil_rigorous(0.0) == 0.5 and b1.ceil_gauss(0.0) == 0.5
    for rho in (1e-4, 0.0178, 0.297, 1.0, 3.0, 20.0):
        assert b1.ceil_rigorous(rho) >= b1.ceil_gauss(rho) - 1e-12
        assert 0.5 <= b1.ceil_gauss(rho) <= 1.0 and b1.ceil_rigorous(rho) <= 1.0
    assert np.isclose(b1.ceil_rigorous(0.08), 0.6)
    assert b1.ceil_rigorous(np.inf) == 1.0
