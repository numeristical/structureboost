"""Tests for the discrete-CRPS loss used by Coarsage(loss_fn='crps_disc')."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

import structureboost as stb
from structureboost.structure_gb_multi import c_crps_disc_link_der_12_vec_sp

DATA_DIR = Path(__file__).parent / "data_for_tests"


def softmax(phi):
    p = np.exp(phi - phi.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def crps_disc(phi, y_bin, midpts):
    """Discrete CRPS: point masses at the bin midpoints, target at y's bin."""
    D = np.abs(midpts[:, None] - midpts[None, :])
    p = softmax(phi)
    return p @ D[:, y_bin] - 0.5 * p @ D @ p


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("m", [2, 3, 8])
def test_crps_disc_gradient_matches_finite_differences(seed, m):
    rng = np.random.default_rng(seed)
    midpts = np.sort(rng.uniform(-5, 5, m))
    n = 10
    phi = rng.normal(scale=2, size=(n, m))
    y_bin = rng.integers(m, size=n).astype(np.int32)

    gh = c_crps_disc_link_der_12_vec_sp(y_bin, softmax(phi), midpts)
    assert gh.shape == (n, 2 * m)

    eps = 1e-6
    for r in range(n):
        fd = np.array([
            (crps_disc(phi[r] + eps * e, y_bin[r], midpts)
             - crps_disc(phi[r] - eps * e, y_bin[r], midpts)) / (2 * eps)
            for e in np.eye(m)])
        np.testing.assert_allclose(gh[r, :m], fd, rtol=1e-6, atol=1e-8)
    # logit gradients sum to zero (shifting all logits changes nothing)
    np.testing.assert_allclose(gh[:, :m].sum(axis=1), 0, atol=1e-12)
    # second half: |gradient|, a positive stand-in for the Hessian
    np.testing.assert_array_equal(gh[:, m:], np.abs(gh[:, :m]))


def test_coarsage_crps_disc_trains():
    df = pd.read_csv(DATA_DIR / "concrete_simplified.csv").sample(
                                                    frac=1, random_state=0)
    X, y = df.iloc[:, :-1], df.strength.to_numpy()
    X_tr, X_te, y_tr, y_te = X.iloc[:800], X.iloc[800:], y[:800], y[800:]
    fc = stb.get_basic_config(X_tr, stb.default_config_dict())

    def fit(num_trees, learning_rate):
        model = stb.Coarsage(num_trees=num_trees, feature_configs=fc,
                             num_coarse_bins=20, max_resolution=500,
                             learning_rate=learning_rate, max_depth=4,
                             loss_fn="crps_disc")
        model.fit(X_tr, y_tr)
        return model.predict_distributions(X_te)

    pdfs = fit(100, 0.05)
    np.testing.assert_allclose(pdfs.probmat.sum(axis=1), 1.0)
    # held-out CRPS improves well beyond the initial distribution
    # (about 9.7 -> 3.5; it was about 3.8 with the previous, wrong gradient)
    assert pdfs.crps_mean(y_te) < 0.5 * fit(1, 0.0).crps_mean(y_te)
