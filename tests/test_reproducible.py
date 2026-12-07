"""Training with graph features is reproducible: with a fixed random seed,
the model does not depend on Python's per-process string-hash seed."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from structureboost import graphs

DATA_DIR = Path(__file__).parent / "data_for_tests"

TRAIN_SCRIPT = r"""
import io, contextlib, sys
import numpy as np, pandas as pd, structureboost as stb
df = pd.read_csv(sys.argv[1])
f = ['auto_premium', 'home_dwell_cov', 'state_abbrev']
tr, te = df['fold_num_2'] >= 3, df['fold_num_2'] == 0
X_tr, X_te, y_tr = df.loc[tr, f], df.loc[te, f], df.has_umbrella[tr]
configs = {
    'span_tree': dict(split_method='span_tree', num_span_trees=2),
    'contraction': dict(split_method='contraction', contraction_size=9,
                        max_splits_to_search=10),
}
for name, cfg in configs.items():
    fc = stb.get_basic_config(X_tr, stb.default_config_dict())
    fc['state_abbrev'].update(cfg)
    fc['state_abbrev']['graph'] = stb.graphs.US_50_and_DC_graph()
    model = stb.StructureBoost(num_trees=15, learning_rate=.1,
                               feature_configs=fc, max_depth=3, subsample=.8,
                               mode='classification', loss_fn='entropy')
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(X_tr, y_tr)
    print(name, ' '.join(repr(float(p)) for p in model.predict(X_te)[:200]))
"""


def _train_with_hash_seed(hash_seed, tmp_path):
    env = dict(os.environ, PYTHONHASHSEED=str(hash_seed))
    # run outside the source tree so the installed package is imported
    out = subprocess.run(
        [sys.executable, "-c", TRAIN_SCRIPT, str(DATA_DIR / "ins_data.csv")],
        env=env, cwd=tmp_path, capture_output=True, text=True, check=True)
    return out.stdout


def test_graph_training_independent_of_hash_seed(tmp_path):
    first = _train_with_hash_seed(1, tmp_path)
    assert first.count("\n") == 2
    assert _train_with_hash_seed(2, tmp_path) == first


def test_ordered():
    assert graphs.ordered({"b", "c", "a"}) == ["a", "b", "c"]
    assert graphs.ordered({3, 1, 2}) == [1, 2, 3]
    assert graphs.ordered(set()) == []
    # mixed types: a fixed order (by type name, then value)
    assert graphs.ordered({"a", 2, 1}) == [1, 2, "a"]
    # edges: sets of vertices, ordered by their sorted members
    edges = {frozenset(e) for e in [("c", "d"), ("b", "a"), ("a", "c")]}
    assert graphs.ordered(edges) == [frozenset(e) for e in
                                     [("a", "b"), ("a", "c"), ("c", "d")]]
    # partitions: sets of sets
    parts = {frozenset([frozenset({"c", "d"}), frozenset({"a", "b"})]),
             frozenset([frozenset({"a"}), frozenset({"b", "c", "d"})])}
    assert graphs.ordered(parts) == [
        frozenset([frozenset({"a"}), frozenset({"b", "c", "d"})]),
        frozenset([frozenset({"a", "b"}), frozenset({"c", "d"})])]


def test_ordered_partition():
    left, right = graphs.ordered_partition(
        frozenset([frozenset({"x", "b"}), frozenset({"a", "z"})]))
    assert (left, right) == (frozenset({"a", "z"}), frozenset({"b", "x"}))
    left, right = graphs.ordered_partition(
        frozenset([frozenset({4, 5}), frozenset({1, 9})]))
    assert left == frozenset({1, 9})


def test_ordered_caches_and_old_pickles():
    g = graphs.US_50_and_DC_graph()
    assert g.ordered_vertices() == sorted(g.vertices)
    assert g.ordered_neighbors("NV") == ["AZ", "CA", "ID", "OR", "UT"]
    # graphs pickled by older versions lack the cache attributes
    del g._ordered_vertices, g._ordered_neighbors_dict
    assert g.ordered_vertices()[0] == "AK"
    assert g.ordered_neighbors("WA") == ["AK", "ID", "OR"]


@pytest.mark.parametrize("method", ["random_edge", "random_vertex"])
def test_random_contraction_reaches_target(method):
    g = graphs.US_50_and_DC_graph()
    for _ in range(20):
        cg = graphs.random_contraction(g, 9, method)
        assert len(cg.vertices) == 9
        merged = sorted(s for v in cg.vertices for s in v.split("_|_"))
        assert merged == sorted(g.vertices)
        assert graphs.is_connected(cg)
