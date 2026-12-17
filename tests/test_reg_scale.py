"""Tests for Coarsage's reg_scale: reg_lambda and gamma in units of the
target's standard deviation for the CRPS losses."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

import structureboost as stb

DATA_DIR = Path(__file__).parent / "data_for_tests"


@pytest.fixture(scope="module")
def concrete():
    df = pd.read_csv(DATA_DIR / "concrete_simplified.csv")
    fold = np.random.default_rng(999).integers(0, 10, df.shape[0])
    X, y = df.iloc[:, :-1], df.strength.to_numpy()
    tr, te = fold <= 7, fold > 7
    fc = stb.get_basic_config(X[tr], stb.default_config_dict())
    return X[tr], y[tr], X[te], y[te], fc


def fit(concrete, y_mult=1.0, num_trees=150, **kw):
    Xtr, ytr, Xte, yte, fc = concrete
    m = stb.Coarsage(num_trees=num_trees, feature_configs=fc,
                     num_coarse_bins=20, max_depth=4, learning_rate=0.05,
                     **kw)
    m.fit(Xtr, ytr * y_mult, verbose=0)
    return m, m.predict_distributions(Xte)


@pytest.mark.parametrize("loss_fn", ["crps", "crps_disc"])
def test_auto_scale_is_std_for_crps(concrete, loss_fn):
    m, _ = fit(concrete, num_trees=5, loss_fn=loss_fn)
    assert m.reg_scale_ == pytest.approx(np.std(concrete[1]))


@pytest.mark.parametrize("loss_fn", ["log_loss_str", "log_loss"])
def test_auto_scale_is_one_for_log_losses(concrete, loss_fn):
    m, _ = fit(concrete, num_trees=5, loss_fn=loss_fn)
    assert m.reg_scale_ == 1.0


def test_none_and_one_match(concrete):
    """reg_scale=None (the earlier behavior) and reg_scale=1 agree."""
    _, p0 = fit(concrete, loss_fn="crps", reg_scale=None)
    _, p1 = fit(concrete, loss_fn="crps", reg_scale=1)
    np.testing.assert_array_equal(p0.binvec, p1.binvec)
    np.testing.assert_array_equal(p0.probmat, p1.probmat)


def test_explicit_scale_matches_auto(concrete):
    _, pa = fit(concrete, loss_fn="crps")
    _, pn = fit(concrete, loss_fn="crps", reg_scale=np.std(concrete[1]))
    np.testing.assert_array_equal(pa.binvec, pn.binvec)
    np.testing.assert_array_equal(pa.probmat, pn.probmat)


@pytest.mark.parametrize("c", [1024.0, 1 / 1024])
def test_crps_model_scales_with_target(concrete, c):
    """With reg_scale='auto', fitting c * y gives the model for y, scaled by
    c; with reg_scale=None it does not, because reg_lambda then has units.
    c is a power of 2 so that scaling is exact in floating point (otherwise
    rounding can flip a near-tie between two splits)."""
    yte = concrete[3]
    _, p1 = fit(concrete, loss_fn="crps")
    _, pc = fit(concrete, y_mult=c, loss_fn="crps")
    np.testing.assert_array_equal(pc.binvec / c, p1.binvec)
    np.testing.assert_array_equal(pc.probmat, p1.probmat)
    assert pc.crps_mean(yte * c) / c == pytest.approx(p1.crps_mean(yte),
                                                      rel=1e-12)
    _, q1 = fit(concrete, loss_fn="crps", reg_scale=None)
    _, qc = fit(concrete, y_mult=c, loss_fn="crps", reg_scale=None)
    assert not np.allclose(qc.probmat, q1.probmat, atol=1e-3)


def test_small_scale_target_learns(concrete):
    """A target with a tiny spread: without scaling, reg_lambda=1 swamps the
    CRPS gradients and the model barely moves from its starting density."""
    yte, c = concrete[3], 1e-3
    _, p_auto = fit(concrete, y_mult=c, loss_fn="crps")
    _, p_none = fit(concrete, y_mult=c, loss_fn="crps", reg_scale=None)
    assert p_auto.crps_mean(yte * c) < 0.8 * p_none.crps_mean(yte * c)


@pytest.mark.parametrize("bad", ["std", 0, -1.0])
def test_bad_reg_scale(concrete, bad):
    with pytest.raises(ValueError):
        fit(concrete, num_trees=5, loss_fn="crps", reg_scale=bad)
