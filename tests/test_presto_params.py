"""PrestoBoost must pass its tree-level settings on to every forest it builds:
at fit, and again when refitting on train + validation (serial and parallel).
Through 0.10.0 these settings were stored but never passed on."""
import numpy as np
import pandas as pd
import pytest
import structureboost as stb
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data_for_tests"

SETTINGS = dict(subsample=0.8, replace=False, min_size_split=7, max_depth=2,
                gamma=0.5, reg_lambda=3, feat_sample_by_tree=0.5,
                feat_sample_by_node=0.75, learning_rate=0.07,
                na_unseen_action='left', prec_digits=4)


def _data():
    df = pd.read_csv(DATA_DIR / 'concrete_simplified.csv')
    X, y = df.iloc[:, :-1], df.strength.to_numpy()
    return X.iloc[:600], y[:600], X.iloc[600:800], y[600:800]


def _check_forests(model):
    assert len(model.forest_list) == model.num_forests
    for i, f in enumerate(model.forest_list):
        g = f.gbtmodel
        for name, val in SETTINGS.items():
            assert getattr(g, name) == val, (i, name, getattr(g, name))
        assert g.random_seed == model.random_seed + i


@pytest.mark.parametrize("n_jobs,refit", [(1, False), (1, True), (2, True)])
def test_settings_reach_every_forest(n_jobs, refit):
    Xtr, ytr, Xva, yva = _data()
    fc = stb.get_basic_config(Xtr, stb.default_config_dict())
    m = stb.PrestoBoost(num_forests=3, num_trees=20, feature_configs=fc,
                        random_seed=11, **SETTINGS)
    m.fit(Xtr, ytr, eval_set=(Xva, yva), refit_train_val=refit,
          n_jobs=n_jobs, verbose=0)
    _check_forests(m)
    pd_ = m.predict_distributions(Xva)
    assert np.all(np.isfinite(pd_.log_loss(yva)))


def test_replace_changes_the_fit():
    """replace was silently ignored before; now the two settings differ."""
    Xtr, ytr, _, _ = _data()
    fc = stb.get_basic_config(Xtr, stb.default_config_dict())
    preds = []
    for replace in (True, False):
        np.random.seed(0)
        m = stb.PrestoBoost(num_forests=2, num_trees=20, feature_configs=fc,
                            replace=replace)
        m.fit(Xtr, ytr, verbose=0)
        preds.append(m.predict_distributions(Xtr.iloc[:50]).probmat)
    assert not np.allclose(preds[0], preds[1])
