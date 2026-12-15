"""Campaign block 4 tests: reproduce block 3's census A-REM values, D_null, null-control calibration."""
import numpy as np
import pytest

from dpdel import b1, b4
from dpdel import privbayes as pb


@pytest.fixture(scope="module")
def census():
    L = b1.load_large()
    return L, pb.PBData(L["X"], L["sizes"])


def test_reproduces_block3_census_eps1_seed0_trial0(census):
    L, P = census
    sg = pb.sigmas(1.0, L["d"], L["n"])
    b = [80, 3, 0, 1]
    old = pb.measure_fresh(P, np.zeros((0, L["d"]), np.int64), sg, np.random.default_rng(b + [0]))
    rows, info = b4.arem_trial(P, L["X"], L["Xtest"], old, sg, b, 0, 1, pb.lambda_star_pb(), with_null=False)
    assert rows[0]["pick_rem1"] == pytest.approx(0.20, abs=1e-12)
    assert rows[0]["pick_rem2_regen"] == pytest.approx(0.45, abs=1e-12)
    assert rows[0]["pick_rem2_ours"] == pytest.approx(0.65, abs=1e-12)  # block 3 OURS-lam*PB value


def test_null_dataset_excludes_targets(census):
    L, P = census
    sg = pb.sigmas(1.0, L["d"], L["n"])
    b = [80, 3, 0, 1]
    ix, targets, decoys = b4.trial_targets(L["n"], L["Xtest"].shape[0], b, 0, 10)
    assert len(set(targets)) == 10 and ix not in targets and all(len(dd) == 20 for dd in decoys)
    nul, R = b4.null_release(P, L["X"], targets, sg, b, 0)
    assert R.shape[0] == 10
    for key in nul["net"][:5]:
        assert int(round(P.table_counts(key, R).sum())) == L["n"] - 10
    assert np.array_equal(nul["R"], L["X"][targets])


def test_null_control_calibrated_toy():
    g = np.random.default_rng(0)
    n, sizes = 3000, np.array([5, 5, 4, 5])
    Xall = np.zeros((n + 1000, 4), np.int64)
    Xall[:, 0] = g.integers(0, 5, len(Xall))
    for j in range(1, 4):
        flip = g.random(len(Xall)) < 0.4
        Xall[:, j] = np.where(flip, g.integers(0, sizes[j], len(Xall)), Xall[:, j - 1] % sizes[j])
    X, Xt = Xall[:n], Xall[n:]
    P = pb.PBData(X, sizes)
    sg = pb.sigmas(4.0, 4, n)
    picks = []
    for rep in range(200):
        b = [7, rep]
        old = pb.measure_fresh(P, np.zeros((0, 4), np.int64), sg, np.random.default_rng(b + [0]))
        rows, _ = b4.arem_trial(P, X, Xt, old, sg, b, 0, 5, 0.37, with_ours=False)
        picks += [r["pick_null"] for r in rows]
    assert abs(np.mean(picks) - 0.5) <= 0.03, np.mean(picks)
