"""Derivatives of the binary log loss with respect to the logit z."""
import numpy as np
import pytest

from structureboost.structure_gb import (c_entropy_link_der_1,
                                         c_entropy_link_der_2,
                                         _entropy_link_der_1,
                                         _entropy_link_der_2)


def log_loss_logit(y, z):
    # -y log(sigmoid z) - (1-y) log(1 - sigmoid z), computed stably
    return np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)


@pytest.mark.parametrize("der_1,der_2", [
    (c_entropy_link_der_1, c_entropy_link_der_2),
    (_entropy_link_der_1, _entropy_link_der_2)])
def test_matches_finite_differences(der_1, der_2):
    rng = np.random.default_rng(0)
    z = rng.normal(scale=4, size=50)
    y = rng.choice([0.0, 1.0, 0.3], size=50)   # labels or soft targets
    h = 1e-4
    fd1 = (log_loss_logit(y, z + h) - log_loss_logit(y, z - h)) / (2 * h)
    fd2 = (log_loss_logit(y, z + h) - 2 * log_loss_logit(y, z)
           + log_loss_logit(y, z - h)) / h**2
    np.testing.assert_allclose(np.asarray(der_1(y, z)), fd1, atol=1e-7)
    np.testing.assert_allclose(np.asarray(der_2(y, z)), fd2, atol=1e-5)


@pytest.mark.parametrize("der_1,der_2", [
    (c_entropy_link_der_1, c_entropy_link_der_2),
    (_entropy_link_der_1, _entropy_link_der_2)])
def test_extreme_logits_are_finite(der_1, der_2):
    # exp(z) overflows for |z| > ~709; the old Hessian gave inf/inf = nan
    z = np.array([-1e4, -800.0, -40.0, 0.0, 40.0, 800.0, 1e4])
    y = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    with np.errstate(over="raise", invalid="raise"):
        g = np.asarray(der_1(y, z))
        h = np.asarray(der_2(y, z))
    np.testing.assert_allclose(g, [-1, -1, 0, -0.5, 0, 1, 1], atol=1e-15)
    assert np.all(np.isfinite(h)) and np.all(h >= 0)
    assert h[3] == 0.25
