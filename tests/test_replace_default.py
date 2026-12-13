"""Coarsage builds every tree on all the rows by default, without random
draws or copies for the row selection."""
from pathlib import Path

import numpy as np
import pandas as pd

import structureboost as stb

DATA_DIR = Path(__file__).parent / "data_for_tests"


def _concrete():
    df = pd.read_csv(DATA_DIR / "concrete_simplified.csv").sample(
                                                    frac=1, random_state=0)
    X, y = df.iloc[:, :-1], df.strength.to_numpy()
    fc = stb.get_basic_config(X.iloc[:700], stb.default_config_dict())
    return X, y, fc


def _fit(X, y, fc, **kw):
    np.random.seed(0)
    m = stb.Coarsage(num_trees=30, feature_configs=fc, max_depth=3,
                     learning_rate=0.1, num_coarse_bins=15,
                     max_resolution=200, **kw)
    m.fit(X.iloc[:700], y[:700], eval_set=(X.iloc[700:], y[700:]), verbose=0)
    return m


def test_coarsage_uses_every_row_by_default():
    m = stb.Coarsage(num_trees=5, max_depth=2)
    assert m.replace is False
    assert m.subsample == 1
    assert m._uses_all_rows()
    assert np.array_equal(m._get_rows_for_tree(17), np.arange(17))


def test_all_rows_path_draws_no_random_numbers():
    m = stb.Coarsage(num_trees=5, max_depth=2)
    state = np.random.get_state()
    m._get_rows_for_tree(1000)
    after = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1])
    assert state[2:] == after[2:]


def test_fit_never_selects_rows_when_using_all(monkeypatch):
    X, y, fc = _concrete()

    def fail(self, num_rows):
        raise AssertionError("row selection should be skipped")
    monkeypatch.setattr(stb.Coarsage, "_get_rows_for_tree", fail)
    _fit(X, y, fc)


def test_no_copy_path_matches_explicit_rows(monkeypatch):
    X, y, fc = _concrete()
    fast = _fit(X, y, fc).predict_distributions(X.iloc[700:])
    # the previous behaviour: an explicit copy of every row, in order
    monkeypatch.setattr(stb.Coarsage, "_uses_all_rows", lambda self: False)
    monkeypatch.setattr(stb.Coarsage, "_get_rows_for_tree",
                        lambda self, n: np.arange(n))
    slow = _fit(X, y, fc).predict_distributions(X.iloc[700:])
    np.testing.assert_array_equal(fast.binvec, slow.binvec)
    np.testing.assert_array_equal(fast.probmat, slow.probmat)


def test_coarsage_bootstrap_still_available():
    m = stb.Coarsage(num_trees=5, max_depth=2, replace=True)
    assert not m._uses_all_rows()
    rows = m._get_rows_for_tree(1000)
    assert len(rows) == 1000
    assert len(np.unique(rows)) < 1000
