"""Coarsage auto bins on targets with few unique values: the random
quantiles repeat, and the missing bin points are topped up from the unused
unique values of y."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

import structureboost as stb

DATA_DIR = Path(__file__).parent / "data_for_tests"


@pytest.fixture(scope="module")
def concrete():
    df = pd.read_csv(DATA_DIR / "concrete_simplified.csv")
    X, y = df.iloc[:, :-1], df.strength.to_numpy()
    return X, y, stb.get_basic_config(X, stb.default_config_dict())


def fit(concrete, y, num_coarse_bins, loss_fn="log_loss_str"):
    X, _, fc = concrete
    m = stb.Coarsage(num_trees=40, feature_configs=fc,
                     num_coarse_bins=num_coarse_bins, max_depth=3,
                     learning_rate=0.05, loss_fn=loss_fn)
    m.fit(X, y, verbose=0)
    return m


def skewed_int(n):
    """Integer target where most rows share a few values (as with wine
    quality or game scores), so random quantiles repeat."""
    return np.minimum(np.random.default_rng(0).geometric(0.5, n), 15).astype(float)


@pytest.mark.parametrize("loss_fn", ["log_loss_str", "crps"])
@pytest.mark.parametrize("num_coarse_bins", [5, 10])
def test_discrete_target_fits(concrete, loss_fn, num_coarse_bins):
    y = skewed_int(len(concrete[1]))
    m = fit(concrete, y, num_coarse_bins, loss_fn)
    # every tree gets the full number of distinct bins
    assert all(len(np.unique(bv)) == num_coarse_bins + 1
               for bv in m.binpt_vec_list)
    p = m.predict_distributions(concrete[0].iloc[:20])
    np.testing.assert_allclose(np.asarray(p.probmat).sum(axis=1), 1, atol=1e-9)


def test_rounded_target_fits(concrete):
    """Nine unique values; 5 bins needs 3 interior points."""
    y = np.round(concrete[1] / 10) * 10
    m = fit(concrete, y, 5)
    assert all(len(np.unique(bv)) == 6 for bv in m.binpt_vec_list)


def test_too_few_unique_values_raises(concrete):
    y = np.round(concrete[1] / 10) * 10  # 9 unique values, 7 interior
    with pytest.raises(ValueError, match="distinct interior bin points"):
        fit(concrete, y, 10)


@pytest.mark.parametrize("bin_interp", ["midpt", "runif"])
def test_sampled_points_are_sorted(concrete, bin_interp):
    """The interior edges come from consecutive sampled points in increasing
    order: with 'midpt' each is the midpoint of two neighbours, and with
    'runif' each lies between two neighbours."""
    X, y, fc = concrete
    nb = 10
    m = stb.Coarsage(num_trees=5, max_depth=3, feature_configs=fc, num_coarse_bins=nb,
                     bin_interp=bin_interp, range_extension='none')
    m.analyze_y_train(y)
    for seed in range(20):
        binvec = m.get_bin_pts(y, random_seed=seed)
        np.random.seed(seed)
        pts = m.get_pts_to_sample(y)
        s = np.sort(np.random.choice(pts, replace=False, size=nb))
        inner = binvec[1:-1]
        assert len(inner) == nb - 1
        if bin_interp == "midpt":
            np.testing.assert_allclose(inner, (s[1:] + s[:-1]) / 2)
        else:
            assert np.all((inner >= s[:-1]) & (inner <= s[1:]))


def test_fixed_rss_uses_every_candidate(concrete):
    """fixed-rss drops one sampled point to make room for the end points; it
    must be a random one, so the lowest interior edge is used too."""
    X, y, fc = concrete
    edges = np.linspace(y.min(), y.max(), 12)
    m = stb.Coarsage(num_trees=5, max_depth=3, feature_configs=fc,
                     num_coarse_bins=5, binpt_method='fixed-rss',
                     binpt_vec=edges)
    m.analyze_y_train(y)
    used = np.unique(np.concatenate([m.get_bin_pts(y, random_seed=s)
                                     for s in range(200)]))
    np.testing.assert_array_equal(used, edges)
