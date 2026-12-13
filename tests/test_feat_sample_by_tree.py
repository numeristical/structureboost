"""feat_sample_by_tree must limit the features each tree may split on."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import structureboost as stb

DATA_DIR = Path(__file__).parent / "data_for_tests"


def _record_features(monkeypatch, cls):
    seen = []
    orig = cls._add_train_next_tree

    def wrapped(self, features_for_tree, X_train, y_g_h_train, index):
        seen.append(features_for_tree)
        return orig(self, features_for_tree, X_train, y_g_h_train, index)
    monkeypatch.setattr(cls, "_add_train_next_tree", wrapped)
    return seen


@pytest.mark.parametrize("fs, expected", [(1, 8), (0.5, 4), (3, 3)])
def test_coarsage_trees_get_sampled_features(monkeypatch, fs, expected):
    df = pd.read_csv(DATA_DIR / "concrete_simplified.csv")
    X, y = df.iloc[:, :-1], df.strength.to_numpy()
    assert X.shape[1] == 8
    fc = stb.get_basic_config(X, stb.default_config_dict())
    seen = _record_features(monkeypatch, stb.Coarsage)
    m = stb.Coarsage(num_trees=6, feature_configs=fc, max_depth=2,
                     num_coarse_bins=10, max_resolution=100,
                     feat_sample_by_tree=fs)
    m.fit(X, y, verbose=0)
    assert len(seen) == 6
    assert all(len(f) == expected for f in seen)
    assert all(set(f) <= set(X.columns) for f in seen)
    if expected < 8:   # different trees should see different subsets
        assert len({tuple(sorted(f)) for f in seen}) > 1
    used = {dt.dec_tree.get("split_feature") for dt in m.dec_tree_list} - {None}
    assert used <= set().union(*map(set, seen))


def test_structureboost_respects_feat_sample_by_tree(monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 6)), columns=list("abcdef"))
    y = X.a.to_numpy() + rng.normal(size=300)
    fc = stb.get_basic_config(X, stb.default_config_dict())
    seen = _record_features(monkeypatch, stb.StructureBoost)
    m = stb.StructureBoost(num_trees=5, feature_configs=fc, max_depth=2,
                           mode="regression", feat_sample_by_tree=2)
    m.fit(X, y)
    assert [len(f) for f in seen] == [2] * 5
