"""binpt_method='atomic': Coarsage for a discrete target with known values."""
import numpy as np
import pandas as pd
import pytest
import structureboost as stb


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.uniform(size=n)})
    # 0 on about 65% of rows (more when a > 0), otherwise a count up to 60
    y = np.where(rng.uniform(size=n) < 0.5 + 0.3 * (X.a > 0), 0.0,
                 np.minimum(np.round(rng.gamma(2, 3 + 2 * X.b)), 60))
    sup = np.arange(0, 61.0)
    edges = np.concatenate([[-0.5], (sup[1:] + sup[:-1]) / 2, [60.5]])
    return X, y, edges


def _model(method, edges, X, **kw):
    return stb.Coarsage(num_trees=2000, max_depth=3, binpt_method=method,
                        binpt_vec=edges, num_coarse_bins=20,
                        feature_configs=stb.get_basic_config(
                            X, stb.default_config_dict()),
                        loss_fn="log_loss_str", learning_rate=0.05,
                        max_resolution=len(edges) + 40, **kw)


def _fit(m, X, y):
    m.fit(X[:2000], y[:2000], eval_set=(X[2000:2500], y[2000:2500]),
          early_stop_past_steps=3, verbose=0)
    return m


def test_start_is_value_frequencies():
    X, y, edges = _data()
    m = _fit(_model("atomic", edges, X, atomic_init_mix=0.0), X, y)
    counts = np.histogram(y[:2000], bins=edges)[0]
    np.testing.assert_allclose(m.init_pdf.probvec, counts / counts.sum())
    np.testing.assert_array_equal(m.init_pdf.binvec, edges)


def test_start_mixes_in_histogram():
    X, y, edges = _data()
    m = _fit(_model("atomic", edges, X, atomic_init_mix=0.2), X, y)
    counts = np.histogram(y[:2000], bins=edges)[0]
    p = m.init_pdf.probvec
    assert np.isclose(p.sum(), 1)
    # unseen values keep some probability
    assert np.all(p[counts == 0] > 0)
    # 0.8 * frequency plus 0.2 * a histogram share in [0, 1]
    f0 = counts[0] / counts.sum()
    assert 0.8 * f0 <= p[0] <= 0.8 * f0 + 0.2


def test_common_value_isolated_in_most_trees():
    X, y, edges = _data()
    m = _fit(_model("atomic", edges, X), X, y)
    # the cut point between 0 and 1 is in every tree that drew a quantile
    # below the share of zeros: nearly all of them
    has_cut = np.mean([0.5 in set(np.round(b, 6)) for b in m.binpt_vec_list])
    assert has_cut > 0.9
    m2 = _fit(_model("fixed-rss", edges, X), X, y)
    has_cut2 = np.mean([0.5 in set(np.round(b, 6)) for b in m2.binpt_vec_list])
    assert has_cut2 < 0.6


def test_learns_point_mass_better_than_fixed_rss():
    X, y, edges = _data()
    Xte, yte = X[2500:], y[2500:]
    lls = {}
    for method in ("atomic", "fixed-rss"):
        m = _fit(_model(method, edges, X), X, y)
        pdf = m.predict_distributions(Xte)
        p = pdf.probmat[np.arange(len(yte)),
                        np.searchsorted(pdf.binvec, yte, side="right") - 1]
        lls[method] = -np.mean(np.log(np.maximum(p, 1e-6)))
        if method == "atomic":
            p0 = pdf.probmat[:, 0].mean()
            assert p0 == pytest.approx(np.mean(yte == 0), abs=0.05)
    assert lls["atomic"] < lls["fixed-rss"]


def test_bins_count_and_range():
    X, y, edges = _data()
    m = _fit(_model("atomic", edges, X), X, y)
    for b in m.binpt_vec_list:
        assert b[0] == edges[0] and b[-1] == edges[-1]
        assert len(b) == 21  # num_coarse_bins + 1
        assert np.all(np.isin(b, edges))


def test_reproducible():
    X, y, edges = _data()
    p1 = _fit(_model("atomic", edges, X), X, y).predict_distributions(X[2500:])
    p2 = _fit(_model("atomic", edges, X), X, y).predict_distributions(X[2500:])
    np.testing.assert_array_equal(p1.probmat, p2.probmat)


def test_bad_arguments():
    X, y, edges = _data()
    with pytest.raises(ValueError, match="binpt_vec"):
        stb.Coarsage(num_trees=10, max_depth=2, binpt_method="atomic",
                     num_coarse_bins=10)
    with pytest.raises(ValueError, match="atomic_init_mix"):
        _model("atomic", edges, X, atomic_init_mix=1.5)
    with pytest.raises(ValueError, match="atomic_uniform_frac"):
        _model("atomic", edges, X, atomic_uniform_frac=-0.1)
