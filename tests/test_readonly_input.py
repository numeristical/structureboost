"""Prediction from read-only feature arrays.

pandas 3 returns read-only views from DataFrame.to_numpy(). When that view
is already C-contiguous float64 (for instance, a frame with one float
column), np.ascontiguousarray hands it through uncopied, so the Cython
prediction code must accept read-only input."""
import numpy as np
import pandas as pd
import pytest

import structureboost as stb


def readonly(a):
    a = np.ascontiguousarray(a, dtype=np.float64)
    a.flags.writeable = False
    return a


@pytest.fixture(scope="module")
def one_feature():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=400)})
    y = 2 * X["a"].to_numpy() + rng.normal(size=400)
    m = stb.Coarsage(num_trees=20, max_depth=3, num_coarse_bins=8)
    m.fit(X, y, verbose=0)
    return m, X


def test_coarsage_readonly_array(one_feature):
    m, X = one_feature
    expected = m.predict_distributions(X.to_numpy().copy()).probmat
    got = m.predict_distributions(readonly(X.to_numpy())).probmat
    np.testing.assert_array_equal(got, expected)


def test_coarsage_one_float_column_frame(one_feature):
    # under pandas 3 this frame's to_numpy() is read-only and C-contiguous
    m, X = one_feature
    expected = m.predict_distributions(X.to_numpy().copy()).probmat
    np.testing.assert_array_equal(m.predict_distributions(X).probmat, expected)
    np.testing.assert_array_equal(m.predict_proba(X.iloc[:5]), expected[:5])
