"""num_threads must not change any result."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from scipy.special import softmax

import structureboost as stb
from structureboost import coarsage
from structureboost.structure_gb_multi import (crps_exact_link_der_12,
                                               run_row_blocks)

DATA_DIR = Path(__file__).parent / "data_for_tests"


@pytest.mark.parametrize("num_threads", [2, 3, 8, 1000])
def test_apply_tree_updates_same_for_any_thread_count(num_threads):
    rng = np.random.default_rng(0)
    n = 101
    old_bv = np.sort(np.r_[0, rng.uniform(0, 10, 30), 10])
    lp = np.log(softmax(rng.normal(size=(n, 31)), axis=1))
    trees = [(np.sort(np.r_[0, rng.uniform(0, 10, 7), 10]),
              rng.normal(size=(n, 8))) for _ in range(3)]
    args = (lp, old_bv, [d for _, d in trees], [b for b, _ in trees], 0.1)
    ref = coarsage.apply_tree_updates(*args)
    out = coarsage.apply_tree_updates(*args, num_threads=num_threads)
    for a, b in zip(ref, out):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("num_threads", [2, 5, 1000])
def test_crps_gradient_same_for_any_thread_count(num_threads):
    rng = np.random.default_rng(1)
    n = 97
    fine = np.sort(np.r_[0, rng.uniform(0, 10, 40), 10])
    P = softmax(rng.normal(size=(n, 41)), axis=1)
    coarse = np.sort(np.r_[-1, rng.uniform(0, 10, 9), 11])
    y = rng.uniform(-1, 11, n)
    ref = crps_exact_link_der_12(y, fine, P, coarse)
    out = crps_exact_link_der_12(y, fine, P, coarse, num_threads=num_threads)
    np.testing.assert_array_equal(ref, out)


def test_run_row_blocks_covers_every_row_once():
    for n in [0, 1, 7, 100]:
        for nt in [1, 2, 3, 16]:
            seen = []
            run_row_blocks(n, nt, lambda a, b: seen.extend(range(a, b)))
            assert sorted(seen) == list(range(n))


def test_run_row_blocks_rejects_bad_thread_count():
    with pytest.raises(ValueError):
        run_row_blocks(10, 0, lambda a, b: None)


def test_run_row_blocks_raises_worker_errors():
    def work(a, b):
        raise RuntimeError("boom")
    with pytest.raises(RuntimeError):
        run_row_blocks(10, 3, work)


@pytest.mark.parametrize("loss_fn", ["crps", "log_loss_str"])
def test_fitted_model_same_for_any_thread_count(loss_fn):
    df = pd.read_csv(DATA_DIR / "concrete_simplified.csv").sample(
                                                    frac=1, random_state=0)
    X, y = df.iloc[:, :-1], df.strength.to_numpy()
    fc = stb.get_basic_config(X.iloc[:700], stb.default_config_dict())
    preds = []
    for nt in [1, 4]:
        m = stb.Coarsage(num_trees=40, feature_configs=fc, max_depth=3,
                         learning_rate=0.1, num_coarse_bins=15,
                         max_resolution=200, loss_fn=loss_fn, num_threads=nt)
        m.fit(X.iloc[:700], y[:700], eval_set=(X.iloc[700:], y[700:]),
              verbose=0)
        p = m.predict_distributions(X.iloc[700:])
        preds.append((p.binvec, p.probmat, list(m.eval_results)))
    np.testing.assert_array_equal(preds[0][0], preds[1][0])
    np.testing.assert_array_equal(preds[0][1], preds[1][1])
    assert preds[0][2] == preds[1][2]


@pytest.mark.parametrize("seed", range(6))
def test_coarse_bin_probs_matches_bins_to_probs(seed):
    from structureboost.pdf_group import PdfGroup
    rng = np.random.default_rng(seed)
    n = 50
    fine = np.sort(np.r_[0, rng.uniform(0, 10, 40), 10])
    P = softmax(rng.normal(scale=2, size=(n, 41)), axis=1)
    P[:, 5] = 0.0
    P /= P.sum(axis=1, keepdims=True)
    lo, hi = [(0, 10), (2, 8), (0, 7), (3, 10)][seed % 4]
    coarse = np.sort(np.r_[lo, rng.uniform(lo, hi, 9), hi])
    if seed == 5:                 # coarse edges that are already fine edges
        coarse = fine[::5]
    expected = PdfGroup(fine, probmat=P).bins_to_probs(coarse)
    for nt in [1, 3]:
        got = coarsage.coarse_bin_probs(P, fine, coarse, num_threads=nt)
        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-15)
