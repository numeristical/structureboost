"""CRPS of a PdfDiscrete (piecewise-uniform density) against a test value."""
import numpy as np
import pytest

from structureboost.pdf_discrete import PdfDiscrete
from structureboost.pdf_group import PdfGroup


def crps_numeric(pdf, y, n=400_001):
    """integral of (F(x) - 1{x >= y})^2 dx by the trapezoid rule."""
    lo = min(pdf.binvec[0], y) - 1
    hi = max(pdf.binvec[-1], y) + 1
    # include y and every bin point exactly, so the integrand's kinks and
    # its jump at y fall on grid points
    x = np.unique(np.concatenate([np.linspace(lo, hi, n), pdf.binvec, [y]]))
    cum = np.concatenate(([0.0], np.cumsum(pdf.probvec)))
    F = np.interp(x, pdf.binvec, cum)
    left = x < y
    total = 0.0
    for mask, target in [(left | (x == y), 0.0), (x >= y, 1.0)]:
        xs, fs = x[mask], F[mask]
        total += np.sum((np.diff(xs)) * ((fs[1:] - target) ** 2
                        + (fs[:-1] - target) ** 2) / 2)
    return total


def random_pdf(rng, m):
    binvec = np.sort(rng.uniform(-5, 5, m + 1))
    return PdfDiscrete(binvec, rng.dirichlet(np.ones(m)))


@pytest.mark.parametrize("seed", range(4))
def test_crps_matches_numeric_integration(seed):
    rng = np.random.default_rng(seed)
    pdf = random_pdf(rng, 6)
    b = pdf.binvec
    test_vals = np.concatenate([
        rng.uniform(b[0], b[-1], 5),          # inside the support
        b,                                    # on every bin point
        [b[0] - 0.3, b[0] - 7, b[-1] + 0.2, b[-1] + 9]])   # outside
    for y in test_vals:
        assert pdf.crps_single_pt(y) == pytest.approx(
            crps_numeric(pdf, y), rel=1e-6, abs=1e-8), y


def test_crps_outside_support_grows_with_distance():
    pdf = PdfDiscrete(np.array([0., 1., 3., 4., 7.]),
                      np.array([.1, .4, .3, .2]))
    at_left, at_right = pdf.crps_single_pt(0.0), pdf.crps_single_pt(7.0)
    assert pdf.crps_single_pt(-3.0) == pytest.approx(at_left + 3)
    assert pdf.crps_single_pt(12.0) == pytest.approx(at_right + 5)


def test_crps_point_mass_like_pdf_is_absolute_error():
    # a very narrow bin approximates a point mass, where CRPS = |x - y|
    pdf = PdfDiscrete(np.array([2.0, 2.0 + 1e-9]), np.array([1.0]))
    for y in [-1.0, 1.5, 2.5, 10.0]:
        assert pdf.crps_single_pt(y) == pytest.approx(abs(2.0 - y), abs=1e-8)


def test_crps_mean_of_group():
    rng = np.random.default_rng(7)
    binvec = np.linspace(0, 10, 11)
    probmat = rng.dirichlet(np.ones(10), size=5)
    y = np.array([-2.0, 0.0, 3.3, 10.0, 14.0])
    expected = np.mean([PdfDiscrete(binvec, p).crps_single_pt(v)
                        for p, v in zip(probmat, y)])
    assert PdfGroup(binvec, probmat=probmat).crps_mean(y) == pytest.approx(
        expected)
    assert expected == pytest.approx(np.mean(
        [crps_numeric(PdfDiscrete(binvec, p), v) for p, v in zip(probmat, y)]),
        rel=1e-6)


def test_group_crps_per_row_matches_numeric():
    rng = np.random.default_rng(11)
    binvec = np.sort(rng.uniform(-5, 5, 9))
    probmat = rng.dirichlet(np.ones(8), size=40)
    y = np.concatenate([rng.uniform(-6, 6, 30), binvec[:5],
                        [binvec[0], binvec[-1], -20.0, 30.0, 0.0]])
    got = PdfGroup(binvec, probmat=probmat).crps(y)
    assert got.shape == (40,)
    for p, v, g in zip(probmat, y, got):
        assert g == pytest.approx(crps_numeric(PdfDiscrete(binvec, p), v),
                                  rel=1e-6, abs=1e-8)


def test_crps_accepts_lists_and_noncontiguous_input():
    rng = np.random.default_rng(3)
    binvec = np.linspace(0, 4, 5)
    big = rng.dirichlet(np.ones(4), size=6)
    probmat = np.asfortranarray(big)[::2]          # strided rows
    y = [0.5, 2.0, 5.0]
    expected = [PdfDiscrete(binvec, p).crps_single_pt(v)
                for p, v in zip(probmat, y)]
    assert PdfGroup(list(binvec), probmat=probmat).crps(y) == pytest.approx(
        expected)


def test_crps_zero_width_bin():
    # a repeated bin point (zero-width bin with zero probability)
    binvec = np.array([0., 1., 1., 3.])
    p = np.array([.5, 0., .5])
    for y in [-1., 0.5, 1., 2., 4.]:
        assert PdfDiscrete(binvec, p, check_sum=False).crps_single_pt(y) == \
            pytest.approx(crps_numeric(PdfDiscrete(binvec, p), y), rel=1e-6,
                          abs=1e-8)


def test_crps_and_log_loss_reject_wrong_length():
    g = PdfGroup(np.linspace(0, 1, 3), probmat=np.full((4, 2), .5))
    with pytest.raises(ValueError):
        g.crps([0.5] * 3)
    with pytest.raises(ValueError):
        g.log_loss([0.5] * 5)


def test_densities_and_log_loss_match_pdf_density():
    rng = np.random.default_rng(5)
    binvec = np.sort(rng.uniform(0, 10, 7))
    probmat = rng.dirichlet(np.ones(6), size=12)
    y = np.concatenate([rng.uniform(-1, 11, 8), [binvec[0], binvec[2],
                                                 binvec[-1], 20.0]])
    g = PdfGroup(binvec, probmat=probmat)
    expected = np.array([PdfDiscrete(binvec, p).density(np.array([v]))[0]
                         for p, v in zip(probmat, y)])
    assert g.densities(y) == pytest.approx(expected)
    assert g.log_loss(y) == pytest.approx(
        -np.mean(np.log(np.maximum(expected, 1e-16))))


def test_crps_accepts_read_only_arrays():
    binvec = np.linspace(0, 4, 5)
    probmat = np.full((3, 4), .25)
    y = np.array([0.5, 2.0, 5.0])
    for a in (binvec, probmat, y):
        a.flags.writeable = False
    expected = [PdfDiscrete(binvec, p).crps_single_pt(v)
                for p, v in zip(probmat, y)]
    assert PdfGroup(binvec, probmat=probmat).crps(y) == pytest.approx(expected)
