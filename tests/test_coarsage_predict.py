"""Tests for the fast Coarsage prediction path (coarsage.tensor_result_sum_fine)."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

import structureboost as stb
from structureboost import coarsage

DATA_DIR = Path(__file__).parent / "data_for_tests"


def reference_sum_fine(coarse_pred, bv_mat, fine_binpts, lr):
    """Straightforward version of tensor_result_sum_fine.

    Fine bin f lies in coarse bin c of tree i when
    bv_mat[i, c] <= fine_binpts[f] < bv_mat[i, c+1]; fine bins outside a
    tree's range use its first or last bin.
    """
    num_rows, nt, num_cb = coarse_pred.shape
    num_fi = len(fine_binpts) - 1
    out = np.zeros((num_rows, num_fi))
    for i in range(nt):
        last_bin = min(bv_mat.shape[1] - 1, num_cb) - 1
        bins = np.searchsorted(bv_mat[i], fine_binpts[:-1], side="right") - 1
        bins = np.clip(bins, 0, last_bin)
        out += coarse_pred[:, i, bins]
    return lr * out


def random_problem(rng, num_rows, num_trees, num_cb, num_fine_extra=0,
                   extend_fine=False):
    """Random trees whose bin edges are all points of the fine grid."""
    pts = np.sort(rng.uniform(0, 100, size=num_trees * (num_cb - 1) + 50))
    lo, hi = -1.0, 101.0
    bv_mat = np.empty((num_trees, num_cb + 1))
    for i in range(num_trees):
        inner = np.sort(rng.choice(pts, num_cb - 1, replace=False))
        bv_mat[i] = np.concatenate(([lo], inner, [hi]))
    fine = np.unique(np.concatenate([bv_mat.ravel(),
                                     rng.choice(pts, num_fine_extra)]))
    if extend_fine:  # fine grid wider than every tree's range
        fine = np.concatenate(([lo - 5, lo - 2], fine, [hi + 3]))
    coarse_pred = rng.normal(size=(num_rows, num_trees, num_cb))
    return coarse_pred, bv_mat, fine


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("num_rows,num_trees,num_cb", [
    (1, 1, 2), (7, 3, 4), (50, 40, 10), (20, 200, 50)])
def test_sum_fine_matches_reference(seed, num_rows, num_trees, num_cb):
    rng = np.random.default_rng(seed)
    coarse_pred, bv_mat, fine = random_problem(rng, num_rows, num_trees,
                                               num_cb, num_fine_extra=30)
    out = coarsage.tensor_result_sum_fine(coarse_pred, bv_mat, fine, 0.02)
    assert out.shape == (num_rows, len(fine) - 1)
    np.testing.assert_allclose(
        out, reference_sum_fine(coarse_pred, bv_mat, fine, 0.02),
        rtol=1e-10, atol=1e-12)


def test_sum_fine_fine_grid_wider_than_trees():
    # Fine bins outside a tree's range use its first/last bin. (The previous
    # implementation read past the end of the arrays in this case.)
    rng = np.random.default_rng(1)
    coarse_pred, bv_mat, fine = random_problem(rng, 10, 15, 6,
                                               extend_fine=True)
    out = coarsage.tensor_result_sum_fine(coarse_pred, bv_mat, fine, 0.1)
    np.testing.assert_allclose(
        out, reference_sum_fine(coarse_pred, bv_mat, fine, 0.1),
        rtol=1e-10, atol=1e-12)


def test_sum_fine_uses_first_trees_and_any_layout():
    # bv_mat may list more trees than coarse_pred uses (num_trees_to_use),
    # and inputs need not be C-contiguous or float64.
    rng = np.random.default_rng(2)
    coarse_pred, bv_mat, fine = random_problem(rng, 12, 30, 8)
    expected = reference_sum_fine(coarse_pred[:, :20], bv_mat[:20], fine, 0.05)
    fine_strided = np.repeat(fine, 2)[::2]          # non-contiguous view
    assert not fine_strided.flags.c_contiguous
    out = coarsage.tensor_result_sum_fine(
        np.asfortranarray(coarse_pred[:, :20]), bv_mat, fine_strided, 0.05)
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-12)


def test_sum_fine_empty_inputs():
    bv_mat = np.array([[0.0, 1.0, 2.0]])
    fine = np.array([0.0, 1.0, 2.0])
    out = coarsage.tensor_result_sum_fine(np.zeros((0, 1, 2)), bv_mat, fine, 0.1)
    assert out.shape == (0, 2)


@pytest.fixture(scope="module")
def small_coarsage_model():
    df = pd.read_csv(DATA_DIR / "concrete_simplified.csv")
    X, y = df.iloc[:, :-1], df.strength.to_numpy()
    fc = stb.get_basic_config(X, stb.default_config_dict())
    model = stb.Coarsage(num_trees=40, feature_configs=fc, num_coarse_bins=20,
                         max_resolution=500, learning_rate=0.05, max_depth=4)
    model.fit(X, y)
    return model, X


@pytest.mark.parametrize("num_trees_to_use", [-1, 15])
def test_predict_distributions_matches_reference(small_coarsage_model,
                                                 num_trees_to_use):
    # End-to-end: predict_distributions agrees with the same computation
    # done with the straightforward reference sum.
    model, X = small_coarsage_model
    X_np = X.to_numpy()
    probmat = model.predict_distributions(X_np, num_trees_to_use).probmat

    nt = model.num_trees_for_prediction if num_trees_to_use == -1 else num_trees_to_use
    fine = model.get_fine_binpts(nt)
    coarse = coarsage.predict_with_tensor_c_mc(
        model.pred_tens_float[:nt], model.pred_tens_int[:nt], X_np,
        model.num_classes)
    logits = reference_sum_fine(coarse, np.array(model.binpt_vec_list)[:nt],
                                fine, model.learning_rate)
    init = np.log(np.maximum(model.init_pdf.add_binpts(fine).probvec, 1e-16))
    expected = model.softmax_mat(init + logits)

    assert probmat.shape == expected.shape
    np.testing.assert_allclose(probmat, expected, rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(probmat.sum(axis=1), 1.0)


# --- predict_fine_logits: tree traversal and fine-grid sum in one pass ---

@pytest.fixture(scope="module")
def coarsage_model_categ_nan():
    """Coarsage model with a categorical_int feature and missing values."""
    rng = np.random.default_rng(0)
    n = 3000
    month = rng.integers(1, 13, n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x2[rng.random(n) < 0.15] = np.nan          # missing values in training
    y = (np.sin(month / 12 * 2 * np.pi) * 2 + x1
         + np.nan_to_num(x2) + rng.normal(size=n))
    X = pd.DataFrame({"month": month, "x1": x1, "x2": x2})
    fc = stb.get_basic_config(X, stb.default_config_dict())
    fc["month"] = {"feature_type": "categorical_int",
                   "graph": stb.graphs.cycle_int_graph(1, 12),
                   "split_method": "contraction",
                   "contraction_size": np.inf,
                   "max_splits_to_search": np.inf}
    model = stb.Coarsage(num_trees=30, feature_configs=fc, num_coarse_bins=15,
                         max_resolution=400, learning_rate=0.05, max_depth=4)
    model.fit(X, y)
    model.get_tensors_for_predict()
    # the model must exercise categorical splits and NaN routing
    node_types = model.pred_tens_int[:, :, 0]
    assert np.any(node_types == 2), "no categorical_int splits"
    assert np.any((node_types == 1) & (model.pred_tens_int[:, :, 1] == 2)), "no splits on x2"
    # test rows: include NaNs, and a month (13) never seen in training
    X_test = X.iloc[:400].to_numpy().copy()
    X_test[::7, 1] = np.nan
    X_test[::11, 0] = 13
    return model, X_test


def two_step_logits(model, X, nt):
    """The previous predict path: per-tree leaf values, then the sum."""
    coarse = coarsage.predict_with_tensor_c_mc(
        model.pred_tens_float[:nt], model.pred_tens_int[:nt], X,
        model.num_classes)
    return reference_sum_fine(coarse, np.array(model.binpt_vec_list)[:nt],
                              model.get_fine_binpts(nt), model.learning_rate)


@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
@pytest.mark.parametrize("nt", [1, 10, 30])
def test_predict_fine_logits_matches_two_step(coarsage_model_categ_nan,
                                              chunk_size, nt):
    model, X_test = coarsage_model_categ_nan
    out = coarsage.predict_fine_logits(
        model.pred_tens_float[:nt], model.pred_tens_int[:nt], X_test,
        np.array(model.binpt_vec_list)[:nt], model.get_fine_binpts(nt),
        model.learning_rate, chunk_size=chunk_size)
    np.testing.assert_allclose(out, two_step_logits(model, X_test, nt),
                               rtol=1e-10, atol=1e-12)


def test_predict_fine_logits_input_layouts(coarsage_model_categ_nan):
    # Fortran-ordered features (as DataFrame.to_numpy() can give) and
    # integer feature arrays give the same result.
    model, X_test = coarsage_model_categ_nan
    nt = model.num_trees_for_prediction
    args = (model.pred_tens_float[:nt], model.pred_tens_int[:nt])
    rest = (np.array(model.binpt_vec_list)[:nt], model.get_fine_binpts(nt),
            model.learning_rate)
    expected = coarsage.predict_fine_logits(*args, X_test, *rest)
    np.testing.assert_array_equal(
        coarsage.predict_fine_logits(*args, np.asfortranarray(X_test), *rest),
        expected)
    X_int = np.nan_to_num(X_test).round().astype(np.int64)
    np.testing.assert_allclose(
        coarsage.predict_fine_logits(*args, X_int, *rest),
        two_step_logits(model, X_int.astype(float), nt), rtol=1e-10, atol=1e-12)


def test_predict_fine_logits_empty(coarsage_model_categ_nan):
    model, X_test = coarsage_model_categ_nan
    nt = 5
    out = coarsage.predict_fine_logits(
        model.pred_tens_float[:nt], model.pred_tens_int[:nt], X_test[:0],
        np.array(model.binpt_vec_list)[:nt], model.get_fine_binpts(nt),
        model.learning_rate)
    assert out.shape == (0, len(model.get_fine_binpts(nt)) - 1)


def test_predict_distributions_categ_nan(coarsage_model_categ_nan):
    # End to end on the categorical/NaN model, including a DataFrame input.
    model, X_test = coarsage_model_categ_nan
    nt = model.num_trees_for_prediction
    fine = model.get_fine_binpts(nt)
    init = np.log(np.maximum(model.init_pdf.add_binpts(fine).probvec, 1e-16))
    expected = model.softmax_mat(init + two_step_logits(model, X_test, nt))
    np.testing.assert_allclose(model.predict_distributions(X_test).probmat,
                               expected, rtol=1e-9, atol=1e-14)
    df = pd.DataFrame(X_test, columns=["month", "x1", "x2"])
    np.testing.assert_allclose(model.predict_distributions(df).probmat,
                               expected, rtol=1e-9, atol=1e-14)
