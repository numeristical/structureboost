"""PdfGroup.densitymat is computed from probmat when first used."""
import pickle
import numpy as np
from structureboost.pdf_group import PdfGroup

BV = np.array([0.0, 1.0, 3.0, 4.0])
P = np.array([[0.2, 0.5, 0.3], [0.6, 0.2, 0.2]])


def test_densitymat_from_probmat():
    g = PdfGroup(BV, probmat=P)
    assert g.__dict__['_densitymat'] is None          # not computed yet
    np.testing.assert_array_equal(g.densitymat, P / np.diff(BV))
    assert g.densitymat is g.densitymat                # cached


def test_probmat_from_densitymat_unchanged():
    D = P / np.diff(BV)
    g = PdfGroup(BV, densitymat=D)
    assert g.densitymat is D
    np.testing.assert_allclose(g.probmat, P)


def test_setting_densitymat_and_clearing_both():
    g = PdfGroup(BV, probmat=P)
    D = np.ones((2, 3))
    g.densitymat = D
    assert g.densitymat is D
    g.probmat = None
    g.densitymat = None
    assert g.densitymat is None


def test_pickle_round_trip():
    g = PdfGroup(BV, probmat=P)
    h = pickle.loads(pickle.dumps(g))
    np.testing.assert_array_equal(h.densitymat, g.densitymat)


def test_object_pickled_before_densitymat_was_a_property():
    # older pickles keep 'densitymat' in the instance __dict__
    g = PdfGroup(BV, probmat=P)
    state = dict(g.__dict__)
    del state['_densitymat']
    old = np.full((2, 3), 7.0)                 # whatever was stored is used
    state['densitymat'] = old
    h = PdfGroup.__new__(PdfGroup)
    h.__dict__.update(state)
    assert h.densitymat is old
    np.testing.assert_array_equal(h.densities(np.array([0.5, 0.5])), [7.0, 7.0])
