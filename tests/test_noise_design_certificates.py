"""Checks of the noise-design certificates in scripts/certify_noise_designs.py."""
import importlib.util
import os

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    'certify_noise_designs', os.path.join(_HERE, '..', 'scripts', 'certify_noise_designs.py'))
cnd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cnd)


def test_one_update_matches_closed_form():
    # With one update the optimal exact design has worst-case loss 4/3 (AR(1) at lambda = 1/2).
    c, S = cnd.opt_sigma(1)
    assert abs(c - 4 / 3) < 1e-3
    assert abs(S[0, 1] - 0.5) < 1e-2


@pytest.mark.parametrize('K', [2, 5, 10])
def test_design_is_exact_and_certified(K):
    c, S = cnd.opt_sigma(K)
    lb, w, d = cnd.dual_lower_bound(K)
    assert np.allclose(np.diag(S), 1.0, atol=1e-12)          # every release has its fresh-run marginal
    assert np.linalg.eigvalsh(S).min() > 0                     # a valid correlation matrix
    assert lb <= c + 1e-9                                      # weak duality
    assert c - lb < 2e-3                                       # the certificate is tight
    assert abs(w.sum() - 1) < 1e-9 and (d > 0).all()


@pytest.mark.parametrize('K', [3, 10])
def test_optimal_design_beats_independent_and_ar1(K):
    c, _ = cnd.opt_sigma(K)
    P = cnd.patterns(K + 1)
    ar = cnd.losses(cnd.ar1(K + 1, cnd.lam_K(K)), P).max()
    assert c <= ar + 1e-6
    assert c < K + 1                                           # regeneration costs K + 1
