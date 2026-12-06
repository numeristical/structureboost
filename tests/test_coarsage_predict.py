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
