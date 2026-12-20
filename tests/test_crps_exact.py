"""Tests for the exact CRPS loss used by Coarsage(loss_fn='crps')."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

import structureboost as stb
from structureboost.pdf_discrete import crps_rows
from structureboost.structure_gb_multi import crps_exact_link_der_12

DATA_DIR = Path(__file__).parent / "data_for_tests"


def softmax(phi):
    p = np.exp(phi - phi.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def split_and_shift(fine, p_row, coarse, delta):
    """What a tree does: split the density at the coarse points, add delta_i
    to the log-probability of each piece inside coarse bin i, renormalize."""
    merged = np.union1d(fine, coarse)
    left, right = merged[:-1], merged[1:]
    inside = (left >= fine[0]) & (right <= fine[-1])
    fi = np.clip(np.searchsorted(fine, left, side="right") - 1,
                 0, len(fine) - 2)
    q = np.where(inside, p_row[fi] * (right - left) / np.diff(fine)[fi], 0.0)
    ci = np.clip(np.searchsorted(coarse, left, side="right") - 1,
                 0, len(coarse) - 2)
    with np.errstate(divide="ignore"):
        logq = np.log(q)
    return merged, softmax(logq + delta[ci])


def model_crps(fine, p_row, coarse, delta, y):
    merged, q = split_and_shift(fine, p_row, coarse, delta)
    return crps_rows(merged, q.reshape(1, -1), np.array([y]))[0]


def ab_crps(edges, q, y):
    """CRPS from the A/B form, written out with an explicit F x F matrix."""
    L, R = edges[:-1], edges[1:]
    c, w = (L + R) / 2, R - L
    B = np.abs(c[:, None] - c[None, :])
    B[np.diag_indices_from(B)] = w / 3
    inb = (y >= L) & (y <= R)
    A = np.where(inb, ((y - L) ** 2 + (R - y) ** 2) / (2 * np.where(inb, w, 1)),
                 np.abs(c - y))
    return q @ A - 0.5 * q @ B @ q


def random_case(rng, n_fine=12, n_coarse=5, subset=False):
    fine = np.sort(rng.uniform(-3, 7, n_fine + 1))
    if subset:
        inner = rng.choice(fine[1:-1], n_coarse - 1, replace=False)
    else:
        inner = rng.uniform(fine[0], fine[-1], n_coarse - 1)
    coarse = np.unique(np.concatenate(([fine[0]], inner, [fine[-1]])))
    return fine, coarse


@pytest.mark.parametrize("seed", range(5))
def test_ab_form_matches_crps_integral(seed):
    rng = np.random.default_rng(seed)
    edges = np.sort(rng.uniform(-3, 7, 15))
    q = softmax(rng.normal(scale=2, size=14))
    for y in [edges[0] - 2, edges[0], edges[3], 0.5 * (edges[5] + edges[6]),
              edges[-1], edges[-1] + 4]:
        np.testing.assert_allclose(
            ab_crps(edges, q, y),
            crps_rows(edges, q.reshape(1, -1), np.array([y]))[0],
            rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("subset", [True, False])
def test_gradient_matches_finite_differences(seed, subset):
    rng = np.random.default_rng(seed)
    fine, coarse = random_case(rng, subset=subset)
    m = len(coarse) - 1
    n = 8
    P = softmax(rng.normal(scale=2, size=(n, len(fine) - 1)))
    # targets inside bins, on fine and coarse edges, and outside the support
    y = np.concatenate([rng.uniform(fine[0], fine[-1], n - 4),
                        [fine[2], coarse[1], fine[0] - 1.5, fine[-1] + 3]])

    gh = crps_exact_link_der_12(y, fine, P, coarse)
    assert gh.shape == (n, 2 * m)
    eps = 1e-6
    for r in range(n):
        fd = np.array([
            (model_crps(fine, P[r], coarse, eps * e, y[r])
             - model_crps(fine, P[r], coarse, -eps * e, y[r])) / (2 * eps)
            for e in np.eye(m)])
        np.testing.assert_allclose(gh[r, :m], fd, rtol=1e-6, atol=1e-8)
    # shifting every coarse logit together changes nothing
    np.testing.assert_allclose(gh[:, :m].sum(axis=1), 0, atol=1e-12)
    np.testing.assert_array_equal(gh[:, m:], np.abs(gh[:, :m]))


def test_coarse_bins_beyond_fine_support():
    # coarse edges outside the density's support hold no probability; bins
    # left of the first coarse edge count towards the first coarse bin
    rng = np.random.default_rng(1)
    fine = np.linspace(0, 10, 11)
    coarse = np.array([-2.0, 3.0, 6.5, 12.0])
    P = softmax(rng.normal(size=(3, 10)))
    y = np.array([4.2, -1.0, 11.0])
    gh = crps_exact_link_der_12(y, fine, P, coarse)
    eps = 1e-6
    for r in range(3):
        fd = np.array([
            (model_crps(fine, P[r], coarse, eps * e, y[r])
             - model_crps(fine, P[r], coarse, -eps * e, y[r])) / (2 * eps)
            for e in np.eye(3)])
        np.testing.assert_allclose(gh[r, :3], fd, rtol=1e-6, atol=1e-8)


def test_large_offset_is_stable():
    # the result does not depend on where the axis is, up to rounding
    rng = np.random.default_rng(2)
    fine, coarse = random_case(rng)
    P = softmax(rng.normal(size=(5, len(fine) - 1)))
    y = rng.uniform(fine[0], fine[-1], 5)
    base = crps_exact_link_der_12(y, fine, P, coarse)
    off = 1e6
    moved = crps_exact_link_der_12(y + off, fine + off, P, coarse + off)
    np.testing.assert_allclose(moved, base, rtol=1e-7, atol=1e-9)


def test_input_checks():
    fine = np.array([0.0, 1.0, 2.0])
    coarse = np.array([0.0, 2.0])
    P = np.full((2, 2), 0.5)
    with pytest.raises(ValueError):
        crps_exact_link_der_12([0.5], fine, P, coarse)
    with pytest.raises(ValueError):
        crps_exact_link_der_12([0.5, 1.5], np.array([0.0, 1.0, 1.0]), P, coarse)
    with pytest.raises(ValueError):
        crps_exact_link_der_12([0.5, 1.5], fine, P[:, :1], coarse)


def test_coarsage_crps_trains():
    df = pd.read_csv(DATA_DIR / "concrete_simplified.csv").sample(
                                                    frac=1, random_state=0)
    X, y = df.iloc[:, :-1], df.strength.to_numpy()
    X_tr, X_te, y_tr, y_te = X.iloc[:800], X.iloc[800:], y[:800], y[800:]
    fc = stb.get_basic_config(X_tr, stb.default_config_dict())

    def fit(num_trees, learning_rate):
        model = stb.Coarsage(num_trees=num_trees, feature_configs=fc,
                             num_coarse_bins=20, max_resolution=500,
                             learning_rate=learning_rate, max_depth=4,
                             loss_fn="crps")
        assert model.loss_for_stopping == "crps"
        model.fit(X_tr, y_tr)
        return model.predict_distributions(X_te)

    pdfs = fit(100, 0.05)
    np.testing.assert_allclose(pdfs.probmat.sum(axis=1), 1.0)
    assert pdfs.crps_mean(y_te) < 0.5 * fit(1, 0.0).crps_mean(y_te)


@pytest.mark.parametrize("direction", [-np.inf, np.inf])
@pytest.mark.parametrize("y_on", ["fine", "coarse"])
def test_crps_grad_coarse_edge_one_ulp_from_fine_edge(direction, y_on):
    """A coarse edge one ulp from a fine edge (as Coarsage's midpoint bins
    produce when two pairs of points share a midpoint) leaves a merged bin
    that is empty once the edges are centred. With y on it the gradient
    was NaN; it must match the gradient with the edges equal."""
    fine = np.array([0.0, 0.6822214839251166, 2.0, 40.0])
    e = fine[1]
    near = np.nextafter(e, direction)
    P = np.array([[0.2, 0.5, 0.3]])
    y = np.array([e if y_on == "fine" else near])
    got = crps_exact_link_der_12(y, fine, P, np.array([0.0, near, 40.0]))
    want = crps_exact_link_der_12(y, fine, P, np.array([0.0, e, 40.0]))
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
