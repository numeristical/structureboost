"""Derivatives of the structured entropy loss (c_str_entropy_link_der_12_vec_sp).

For each partition q with weight w_q, the loss adds -w_q log P(B_q(y)),
where B_q(y) is the block of partition q containing the true class y and
P(B) is the softmax probability of the block.
"""
import numpy as np
import pytest

from structureboost.structure_gb_multi import c_str_entropy_link_der_12_vec_sp


def make_rpt(partitions, m):
    rpt = np.zeros((len(partitions), max(len(P) for P in partitions), m),
                   np.int32)
    for q, P in enumerate(partitions):
        for j, block in enumerate(P):
            rpt[q, j, block] = 1
    return rpt


def str_entropy_loss(phi, y, partitions, weights):
    p = np.exp(phi - phi.max())
    p /= p.sum()
    return sum(-w * np.log(p[next(b for b in P if y in b)].sum())
               for P, w in zip(partitions, weights))


PARTITIONS = [[[0, 1], [2, 3], [4, 5]],
              [[0], [1, 2], [3, 4], [5]],
              [[0, 1, 2], [3, 4, 5]]]


def finite_diff_grad(phi, y, weights, h=1e-6):
    eye = np.eye(len(phi))
    return np.array([
        (str_entropy_loss(phi + h * e, y, PARTITIONS, weights)
         - str_entropy_loss(phi - h * e, y, PARTITIONS, weights)) / (2 * h)
        for e in eye])


@pytest.mark.parametrize("weights", [[.2, .2, .2], [.5, .1, .3], [0, .4, .05]])
@pytest.mark.parametrize("seed", range(3))
def test_str_entropy_gradient_matches_finite_differences(weights, seed):
    rng = np.random.default_rng(seed)
    m, n = 6, 8
    weights = np.array(weights, dtype=float)
    phi = rng.normal(scale=1.5, size=(n, m))
    y = rng.integers(m, size=n).astype(np.int32)
    e = np.exp(phi)
    gh = c_str_entropy_link_der_12_vec_sp(y, e, e.sum(axis=1), weights,
                                          make_rpt(PARTITIONS, m))
    for r in range(n):
        np.testing.assert_allclose(gh[r, :m],
                                   finite_diff_grad(phi[r], y[r], weights),
                                   rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("weights", [[.2, .2, .2], [.5, .1, .3]])
@pytest.mark.parametrize("seed", range(3))
def test_str_entropy_hessian_is_positive_upper_bound(weights, seed):
    # The Hessian columns hold sum_q w_q p_j (1 - p_j): positive, and an
    # upper bound on the true second derivative, which can be negative.
    rng = np.random.default_rng(seed)
    m, n = 6, 8
    weights = np.array(weights, dtype=float)
    phi = rng.normal(scale=1.5, size=(n, m))
    y = rng.integers(m, size=n).astype(np.int32)
    e = np.exp(phi)
    p = e / e.sum(axis=1, keepdims=True)
    gh = c_str_entropy_link_der_12_vec_sp(y, e, e.sum(axis=1), weights,
                                          make_rpt(PARTITIONS, m))
    np.testing.assert_allclose(gh[:, m:], weights.sum() * p * (1 - p),
                               rtol=1e-12)
    h = 1e-4
    for r in range(n):
        loss = lambda f: str_entropy_loss(f, y[r], PARTITIONS, weights)
        true_h = np.array([(loss(phi[r] + h * d) - 2 * loss(phi[r])
                            + loss(phi[r] - h * d)) / h**2 for d in np.eye(m)])
        assert np.all(gh[r, m:] >= true_h - 1e-6)
