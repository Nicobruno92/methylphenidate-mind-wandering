"""Tests for the dependent-correlation comparison in cross_marker_reversal.

Checks ``_steiger_z`` / ``_meng_z`` (Analysis/08_cross_marker_reversal/
01_signature_reversal.py) for sign symmetry, a zero statistic at equal
correlations, and nominal Type-I error under a simulated null.
"""
import importlib.util
import os

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPT = os.path.join(_HERE, "..", "Analysis", "08_cross_marker_reversal",
                       "01_signature_reversal.py")
_spec = importlib.util.spec_from_file_location("signature_reversal", _SCRIPT)
sr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sr)

TESTS = [sr._steiger_z, sr._meng_z]
SEED = 20260927


@pytest.mark.parametrize("test_fn", TESTS)
def test_sign_flips_when_swapped(test_fn) -> None:
    """Swapping the two correlations negates Z and keeps p."""
    z1, p1 = test_fn(-0.6, -0.1, 0.3, 20)
    z2, p2 = test_fn(-0.1, -0.6, 0.3, 20)
    assert z1 == pytest.approx(-z2)
    assert p1 == pytest.approx(p2)
    assert z1 < 0


@pytest.mark.parametrize("test_fn", TESTS)
def test_zero_at_equal_correlations(test_fn) -> None:
    """Equal correlations give Z = 0, p = 1."""
    z, p = test_fn(-0.4, -0.4, 0.5, 20)
    assert z == pytest.approx(0.0)
    assert p == pytest.approx(1.0)


@pytest.mark.parametrize("test_fn", TESTS)
def test_type_one_error_under_null(test_fn) -> None:
    """Rejection rate at alpha=.05 is near nominal when rho_ya == rho_yb."""
    rng = np.random.default_rng(SEED)
    # y shares rho=.4 with both a and b; a, b correlate .5 with each other.
    cov = np.array([[1.0, 0.4, 0.4],
                    [0.4, 1.0, 0.5],
                    [0.4, 0.5, 1.0]])
    n, reps = 100, 4000
    rejections = 0
    for _ in range(reps):
        y, a, b = rng.multivariate_normal(np.zeros(3), cov, size=n).T
        r_ya, r_yb, r_ab = (np.corrcoef(y, a)[0, 1], np.corrcoef(y, b)[0, 1],
                            np.corrcoef(a, b)[0, 1])
        rejections += test_fn(r_ya, r_yb, r_ab, n)[1] < 0.05
    assert 0.035 <= rejections / reps <= 0.065
