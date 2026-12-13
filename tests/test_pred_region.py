"""Highest-density prediction regions of PdfDiscrete / PdfGroup."""
import numpy as np
import pytest
from structureboost.pdf_discrete import PdfDiscrete
from structureboost.pdf_group import PdfGroup

BV = np.arange(5.0)


@pytest.mark.parametrize("probs, coverage, expected", [
    # a single bin holds 90%: the region is that bin (was returned empty)
    ([0.05, 0.9, 0.03, 0.02], 0.9, [(1.0, 2.0)]),
    # last included bin is isolated (was dropped)
    ([0.1, 0.5, 0.05, 0.35], 0.9, [(0.0, 2.0), (3.0, 4.0)]),
    ([0.4, 0.05, 0.05, 0.5], 0.9, [(0.0, 1.0), (3.0, 4.0)]),
    # one contiguous run
    ([0.3, 0.4, 0.25, 0.05], 0.9, [(0.0, 3.0)]),
    # everything
    ([0.25, 0.25, 0.25, 0.25], 1.0, [(0.0, 4.0)]),
])
def test_pred_region(probs, coverage, expected):
    d = PdfDiscrete(BV, np.array(probs))
    assert d.pred_region(coverage) == expected


def test_pred_region_matches_its_bins_and_mass():
    rng = np.random.default_rng(0)
    bv = np.sort(np.r_[0, rng.uniform(0, 10, 29), 10])
    for _ in range(50):
        p = rng.dirichlet(np.ones(30) * 0.3)
        d = PdfDiscrete(bv, p)
        for cov in [0.5, 0.8, 0.9, 0.99]:
            bins = d.pred_region_bins(cov)
            region = d.pred_region(cov)
            assert p[bins].sum() >= cov - 1e-12
            covered = sum(bv[b + 1] - bv[b] for b in bins)
            assert np.isclose(sum(r - l for l, r in region), covered)


def test_coverage_reached_despite_rounding():
    # probabilities that sum to slightly under 1 in floating point
    p = np.full(10, 0.1)
    d = PdfDiscrete(np.arange(11.0), p)
    assert len(d.pred_region_bins(1.0)) == 10


def test_group_regions_contain_their_mode():
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.ones(4), size=20)
    g = PdfGroup(BV, probmat=P)
    regions = g.pred_regions(0.9)
    modes = BV[np.argmax(P, axis=1)] + 0.5
    assert g.test_in_pred_regions(modes, 0.9).all()
    assert all(len(r) >= 1 for r in regions)
