"""Tests for the fused density update used while training Coarsage."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from scipy.special import softmax

import structureboost as stb
from structureboost import coarsage
from structureboost.pdf_group import PdfGroup

DATA_DIR = Path(__file__).parent / "data_for_tests"


def random_case(rng, n=6, n_old=25, n_tree=8, lo=-3.0, hi=7.0):
    old_bv = np.sort(np.r_[lo, rng.uniform(lo, hi, n_old - 1), hi])
    P = softmax(rng.normal(scale=2, size=(n, n_old)), axis=1)
    tree_bv = np.sort(np.r_[lo, rng.uniform(lo, hi, n_tree - 1), hi])
    D = rng.normal(size=(n, n_tree))
    return old_bv, P, tree_bv, D


def old_update(P, old_bv, D, tree_bv, lr):
    """The previous training update: update_densities_to_logprobs + softmax."""
    dens = PdfGroup(old_bv, probmat=P).densitymat
    fine = np.unique(np.concatenate((old_bv, tree_bv)))
    logits = coarsage.update_densities_to_logprobs(
        dens, old_bv, D, tree_bv, fine, np.diff(fine), lr)
    return fine, softmax(logits, axis=1)


@pytest.mark.parametrize("seed", range(5))
def test_single_tree_matches_previous_update(seed):
    rng = np.random.default_rng(seed)
    old_bv, P, tree_bv, D = random_case(rng)
    P[:, 3] = 0.0           # an empty bin, floored at eps by both versions
    P /= P.sum(axis=1, keepdims=True)
    fine, expected = old_update(P, old_bv, D, tree_bv, 0.1)
    with np.errstate(divide="ignore"):
        lp = np.log(P)
    bv, logprob, prob = coarsage.apply_tree_updates(lp, old_bv, [D], [tree_bv], 0.1)
    np.testing.assert_array_equal(bv, fine)
    np.testing.assert_allclose(prob, expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.exp(logprob), prob, rtol=1e-12)
    np.testing.assert_allclose(prob.sum(axis=1), 1.0, rtol=1e-14)


@pytest.mark.parametrize("seed", range(5))
def test_several_trees_at_once_match_one_at_a_time(seed):
    rng = np.random.default_rng(seed)
    old_bv, P, _, _ = random_case(rng)
    trees = [random_case(rng)[2:] for _ in range(4)]
    lp = np.log(P)
    bv, lp_seq = old_bv, lp
    for tree_bv, D in trees:
        bv, lp_seq, prob_seq = coarsage.apply_tree_updates(
            lp_seq, bv, [D], [tree_bv], 0.3)
    bv_all, _, prob_all = coarsage.apply_tree_updates(
        lp, old_bv, [D for _, D in trees], [b for b, _ in trees], 0.3)
    np.testing.assert_array_equal(bv_all, bv)
    np.testing.assert_allclose(prob_all, prob_seq, rtol=1e-11, atol=1e-15)


def test_no_trees_returns_input_distribution():
    rng = np.random.default_rng(0)
    old_bv, P, _, _ = random_case(rng)
    bv, logprob, prob = coarsage.apply_tree_updates(np.log(P), old_bv, [], [], 0.1)
    np.testing.assert_array_equal(bv, old_bv)
    np.testing.assert_allclose(prob, P, rtol=1e-12)


def test_mismatched_inputs_raise():
    rng = np.random.default_rng(0)
    old_bv, P, tree_bv, D = random_case(rng)
    with pytest.raises(ValueError):
        coarsage.apply_tree_updates(np.log(P), old_bv, [D], [], 0.1)
    with pytest.raises(ValueError):
        coarsage.apply_tree_updates(np.log(P), old_bv, [D[:2]], [tree_bv], 0.1)


@pytest.mark.parametrize("loss_fn", ["crps", "log_loss_str"])
def test_eval_losses_match_truncated_predictions(loss_fn):
    # Validation predictions are only updated at evaluation steps, several
    # trees at a time; the recorded losses must still be those of the model
    # truncated to the same number of trees.
    df = pd.read_csv(DATA_DIR / "concrete_simplified.csv").sample(
                                                    frac=1, random_state=0)
    X, y = df.iloc[:, :-1], df.strength.to_numpy()
    X_tr, X_va, y_tr, y_va = X.iloc[:700], X.iloc[700:], y[:700], y[700:]
    fc = stb.get_basic_config(X_tr, stb.default_config_dict())
    model = stb.Coarsage(num_trees=60, feature_configs=fc, max_depth=3,
                         learning_rate=0.1, num_coarse_bins=15,
                         max_resolution=200, loss_fn=loss_fn)
    model.fit(X_tr, y_tr, eval_set=(X_va, y_va), eval_freq=10,
              early_stop_past_steps=-1, verbose=0)
    num_steps = 5    # evaluated after 10, 20, ..., 50 trees
    for step in range(num_steps):
        pred = model.predict_distributions(X_va,
                                           num_trees_to_use=(step + 1) * 10)
        expected = (pred.crps_mean(y_va) if model.loss_for_stopping == "crps"
                    else pred.log_loss(y_va))
        assert model.eval_results[step] == pytest.approx(expected, rel=1e-9)
