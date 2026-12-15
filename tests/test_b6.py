"""Campaign block 6 tests. 1-3 run with every pytest call; test 6 (ACS) runs when DPDEL_B6_TEST6=1 (the runner sets it
before Stage E). Tests 4-5 need the worker pool and run inside experiments/run_campaign_b6.py."""
import inspect
import os

import numpy as np
import pytest

from dpdel import accounting as acc
from dpdel import acs
from dpdel import noise_designs as ND
from dpdel import opt_sigma

DESIGNS = ["I", "tree", "nsr", "ar", "opt", "stab0.2"]


# ---------------- test 1: noise designs
@pytest.mark.parametrize("name,c", [("tree", 5.326), ("nsr", 2.785), ("ar", 3.541), ("opt", 2.556), ("stab0.2", 3.067)])
def test1_worst_loss_K10(name, c):
    S, cc = ND.design(name, 10)
    assert abs(cc - c) <= 0.003


def test1_stab_lag1():
    S, c = ND.design("stab0.2", 10)
    assert abs(np.diag(S, 1).mean() - 0.780) <= 0.002
    S, c = ND.design("stab0.2", 30)
    assert abs(c - 4.316) <= 0.005
    assert abs(np.diag(S, 1).mean() - 0.831) <= 0.002


@pytest.mark.parametrize("K", [10, 30])
@pytest.mark.parametrize("name", DESIGNS)
def test1_unit_diag_pd(name, K):
    S, c = ND.design(name, K)
    assert np.allclose(np.diag(S), 1.0, atol=1e-9)
    assert np.linalg.eigvalsh(S).min() > 0


def test1_dual_K60():
    assert ND.dual_lower_bound(60) >= 4.390


# ---------------- test 2: lifetime accounting
@pytest.mark.parametrize("eps_total", [2.0, 4.0, 8.0])
@pytest.mark.parametrize("name", DESIGNS)
def test2_lifetime(name, eps_total):
    import importlib.util
    spec = importlib.util.spec_from_file_location("rb6", os.path.join(os.path.dirname(__file__), "..", "experiments", "run_campaign_b6.py"))
    rb6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb6)
    _, c = ND.design(name, 10)
    sg = rb6.sg_lifetime(eps_total, c, 15)
    assert abs(sg["rho"] * c - sg["rho_total"]) <= 1e-12
    assert abs(acc.eps_from_rho(sg["rho_total"]) - eps_total) <= 1e-9
    assert abs(sg["sig1"] - np.sqrt(15 / (sg["rho"] / 2))) <= 1e-12


# ---------------- test 3: sample_noise_path follows S
def test3_noise_path_corr():
    S, _ = ND.design("stab0.2", 10)
    Z = opt_sigma.sample_noise_path(S, (100_000,), 1.0, np.random.default_rng(3))
    C = np.corrcoef(Z)
    assert np.abs(C - S).max() < 0.02


# ---------------- test 6: ACS pipeline (before Stage E)
need6 = pytest.mark.skipif(os.environ.get("DPDEL_B6_TEST6") != "1", reason="run by the runner before Stage E")


@need6
def test6_incremental_equals_recount():
    g = np.random.default_rng(6)
    sizes = np.array([14, 3, 25, 6, 10, 10, 11, 7, 6, 13])
    X = np.column_stack([g.integers(0, s, 200_000) for s in sizes])
    edges = [(0, 1), (1, 2), (2, 3), (3, 9), (4, 5), (5, 6), (6, 7), (7, 8), (0, 4)]
    cnt = acs.workload_counts(X, sizes, edges)
    alive = np.ones(X.shape[0], bool)
    for _ in range(5):
        B = g.choice(np.flatnonzero(alive), 200, replace=False)
        cnt = acs.workload_sub(cnt, X[B], sizes, edges)
        alive[B] = False
        full = acs.workload_counts(X[alive], sizes, edges)
        assert all(np.array_equal(a, b) for a, b in zip(cnt[0], full[0]))
        assert all(np.array_equal(cnt[1][e], full[1][e]) for e in edges)


@need6
def test6_delta_roundtrip():
    g = np.random.default_rng(7)
    prev = g.integers(0, 20, (50_000, 20)).astype(np.int64)
    new = prev.copy()
    pos = g.choice(prev.shape[0], 700, replace=False)
    new[pos] = g.integers(0, 20, (700, 20))
    blob, k = acs.delta_encode(prev, new)
    assert np.array_equal(acs.delta_decode(prev, blob), new)
    assert np.array_equal(acs.delta_decode(prev, acs.delta_encode(prev, prev)[0]), prev)
    small = g.integers(0, 25, (3000, 20))
    assert acs.csv_bytes(small) == acs.savetxt_bytes(small)     # the fast writer = np.savetxt('%d', ',') byte for byte


@need6
def test6_domain_builder_takes_no_data(monkeypatch):
    params = list(inspect.signature(acs.build_domain).parameters)
    assert params == ["dictionary", "attrs"]
    import zipfile

    def boom(*a, **k):
        raise AssertionError("domain builder touched the data")
    monkeypatch.setattr(zipfile, "ZipFile", boom)
    monkeypatch.setattr(np, "load", boom)
    dct = acs.read_dictionary()
    attrs, swaps = acs.select_attributes(dct)
    dom = acs.build_domain(dct, attrs)
    assert len(dom) == 40 and all(sp["levels"][-1] == "N/A" for sp in dom)
    src = inspect.getsource(acs.build_domain)
    assert "ZIP" not in src and "read_csv" not in src
