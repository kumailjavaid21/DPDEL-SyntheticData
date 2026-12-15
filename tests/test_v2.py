"""v2 tests: (1) BATCH k=1 == single path; (2) SPLIT(1,1) == OURS-1; (3) A-MARG SUBTRACT
R = c(x); (4) REFRESH correlation in the split case; plus release_v2(0.2) == v1 release."""
import numpy as np

from dpdel import deletion, synth, v2


def small(seed=0, sizes=(4, 3, 5, 2, 3), n=600):
    rng = np.random.default_rng(seed)
    dom = synth.Domain(sizes)
    X = np.stack([rng.integers(0, s, n) for s in sizes], 1)
    return dom, X, synth.pair_counts(X, dom)


def same_state(a, b):
    return (np.array_equal(a["S"], b["S"]) and a["edges"] == b["edges"]
            and np.array_equal(a["Zsel"], b["Zsel"]) and np.array_equal(a["counts"], b["counts"])
            and all(np.array_equal(a["Zmeas"][p], b["Zmeas"][p]) for p in a["Zmeas"]))


def test_release_v2_matches_v1():
    dom, X, c = small()
    a = synth.release(c, dom, 1.0, 500, np.random.default_rng(3))
    b = v2.release_v2(c, dom, 1.0, 500, np.random.default_rng(3), 0.2)
    assert same_state(a, b)


def test_batch_k1_equals_single_path():
    dom, X, c = small()
    st = v2.release_v2(c, dom, 1.0, 2000, np.random.default_rng(1))
    for lam in (0.0, 0.1, 1.0):
        a, ia = deletion.delete(st, X[7], "C", dom, np.random.default_rng(9), lam)
        b, ib = v2.delete_v2(st, X[7:8], "C", dom, np.random.default_rng(9), lam)
        assert same_state(a, b) and np.array_equal(ia["replaced"], ib["replaced"])
    a, _ = deletion.delete(st, X[7], "REGEN", dom, np.random.default_rng(9))
    b, _ = v2.delete_v2(st, X[7:8], "REGEN", dom, np.random.default_rng(9))
    assert same_state(a, b)


def test_split_11_equals_ours1():
    dom, X, c = small(2)
    st = v2.release_v2(c, dom, 4.0, 2000, np.random.default_rng(1))
    a, _ = v2.delete_v2(st, X[3:4], "C", dom, np.random.default_rng(5), 1.0)
    b, _ = v2.delete_v2(st, X[3:4], "C", dom, np.random.default_rng(5), 1.0, 1.0)
    assert same_state(a, b)


def test_batch_counts():
    dom, X, c = small(4)
    assert np.allclose(v2.remove_batch(c, X[:50], dom), synth.pair_counts(X[50:], dom))


def test_amarg_subtract_R_equals_cx():
    dom, X, c = small(3)
    st = v2.release_v2(c, dom, 1.0, 2000, np.random.default_rng(1))
    x = X[11]
    new, _ = v2.delete_v2(st, x[None], "C", dom, np.random.default_rng(2), 0.0)
    R_sel, R_meas = v2.amarg_R(st, new, x, dom, 0.0, 0.0)
    cx = v2.onehot_counts(x, dom)
    assert np.max(np.abs(R_sel - cx)) < 1e-9
    for p, r in R_meas.items():
        assert p in new["cmeas"]
        assert np.max(np.abs(r - cx[dom.pidx[p]])) < 1e-9


def test_refresh_split_correlations():
    rng = np.random.default_rng(0)
    for lam_s, lam_m, ss, sm in ((0.1, 1.0, 5.0, 2.0), (0.25, 0.5, 1.0, 3.0)):
        Zs = rng.standard_normal(1_000_000) * ss
        Zm = rng.standard_normal(1_000_000) * sm
        Zs2 = deletion.refresh(Zs, ss, lam_s, rng)
        Zm2 = deletion.refresh(Zm, sm, lam_m, rng)
        for Z, Z2, s, l in ((Zs, Zs2, ss, lam_s), (Zm, Zm2, sm, lam_m)):
            assert abs(Z2.mean()) < 0.01 * s
            assert abs(Z2.var() / s ** 2 - 1) < 0.01
            assert abs(np.corrcoef(Z, Z2)[0, 1] - (1 - l)) < 0.01
