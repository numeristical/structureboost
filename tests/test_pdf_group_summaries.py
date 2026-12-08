"""PdfGroup's vectorized mean, median and quantiles match PdfDiscrete row by row."""
import numpy as np
import pytest

from structureboost.pdf_discrete import PdfDiscrete
from structureboost.pdf_group import PdfGroup


def make_group(seed, n=25, m=12, zero_bins=True):
    rng = np.random.default_rng(seed)
    binvec = np.sort(rng.uniform(-10, 10, m + 1))
    probmat = rng.dirichlet(np.ones(m), size=n)
    if zero_bins:
        # zero-probability bins, including the first and last bin of some rows
        probmat[::3, 0] = 0
        probmat[1::4, -1] = 0
        probmat[2::5, m // 2] = 0
        probmat /= probmat.sum(axis=1, keepdims=True)
    return binvec, probmat, PdfGroup(binvec, probmat=probmat)


@pytest.mark.parametrize("seed", range(3))
def test_mean_and_median_match_pdf_discrete(seed):
    binvec, probmat, g = make_group(seed)
    pdfs = [PdfDiscrete(binvec, p) for p in probmat]
    assert g.mean() == pytest.approx([p.mean() for p in pdfs])
    assert g.median() == pytest.approx([p.median() for p in pdfs])


@pytest.mark.parametrize("seed", range(3))
def test_quantile_matches_pdf_discrete(seed):
    binvec, probmat, g = make_group(seed)
    pdfs = [PdfDiscrete(binvec, p) for p in probmat]
    for q in [0, 1e-9, .05, .25, .5, .9, .999, 1]:
        assert g.quantile(q) == pytest.approx([p.quantile(q) for p in pdfs]), q


def test_quantile_on_cdf_boundaries():
    # quantile values that equal a row's cumulative probability exactly
    binvec = np.array([0., 1., 2., 4., 8.])
    probmat = np.array([[.25, .25, .25, .25], [.5, 0., .25, .25]])
    g = PdfGroup(binvec, probmat=probmat)
    pdfs = [PdfDiscrete(binvec, p) for p in probmat]
    for q in [.25, .5, .75]:
        assert g.quantile(q) == pytest.approx([p.quantile(q) for p in pdfs]), q


@pytest.mark.parametrize("seed", range(3))
def test_quantiles_matrix_matches_pdf_discrete(seed):
    binvec, probmat, g = make_group(seed)
    qs = [.05, .25, .5, .75, .95]
    expected = np.array([PdfDiscrete(binvec, p).quantiles(np.array(qs))
                         for p in probmat])
    got = g.quantiles(qs)
    assert got.shape == (len(probmat), len(qs))
    np.testing.assert_allclose(got, expected)


def test_quantile_widths_and_between_quantiles():
    binvec, probmat, g = make_group(4, zero_bins=False)
    pdfs = [PdfDiscrete(binvec, p) for p in probmat]
    widths = [p.quantile(.9) - p.quantile(.1) for p in pdfs]
    assert g.quantile_widths(.1, .9) == pytest.approx(widths)
    y = np.zeros(len(probmat))
    expected = [(0 >= p.quantile(.1)) and (0 <= p.quantile(.9)) for p in pdfs]
    assert list(g.test_between_quantiles(y, .1, .9)) == expected


def test_cdf_single_val_builds_lookup_lazily():
    pdf = PdfDiscrete(np.array([0., 1., 3.]), np.array([.4, .6]))
    pdf.calculate_cum_prob()
    assert pdf.cum_prob_x_dict is None
    assert pdf.cdf_single_val(1.0) == pytest.approx(.4)
    assert pdf.cdf_single_val(2.0) == pytest.approx(.7)
    # objects pickled by older versions have no such attribute
    del pdf.cum_prob_x_dict
    assert pdf.cdf_single_val(3.0) == pytest.approx(1.0)
