"""Tests for data.py generators: ENUMERATE_ALL (n=4) and UNIFORM_P (n=3 complete set).

Run from src/:
    /home/blaze/.venvs/pennylane/bin/python3 tests/test_data_gen.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from data import (
    _enumerate_all_graphs,
    _generate_balanced,
    _generate_one_graph_uniform_p,
)


class TestEnumerateAllN4(unittest.TestCase):
    """_enumerate_all_graphs(4) must cover every labeled graph on 4 nodes exactly once.

    n=4 has C(4,2)=6 potential edges → 2^6=64 labeled graphs.
    Connected labeled graphs on 4 nodes: 38 (OEIS A001187).
    Disconnected: 64 - 38 = 26.
    """

    def setUp(self):
        self.graphs = _enumerate_all_graphs(4)

    def test_total_count(self):
        self.assertEqual(len(self.graphs), 64)

    def test_label_counts(self):
        n_connected    = sum(1 for g in self.graphs if g.is_connected())
        n_disconnected = sum(1 for g in self.graphs if not g.is_connected())
        self.assertEqual(n_connected,    38)
        self.assertEqual(n_disconnected, 26)

    def test_no_repeated_labeled_graphs(self):
        # Each edge set must appear exactly once.
        edge_sets = [g.edges for g in self.graphs]
        self.assertEqual(len(set(edge_sets)), 64)

    def test_boundary_labels_correct(self):
        # Empty graph (0 edges) must be disconnected.
        empty = next(g for g in self.graphs if len(g.edges) == 0)
        self.assertFalse(empty.is_connected())
        # Complete graph K4 (all 6 edges) must be connected.
        k4 = next(g for g in self.graphs if len(g.edges) == 6)
        self.assertTrue(k4.is_connected())


class TestUniformPCompleteN3(unittest.TestCase):
    """_generate_balanced on n=3 with n_per_class=2 must collect 4 graphs
    with distinct labeled edge structures (same adjacency matrix = same graph).

    n=3 has 8 labeled graphs total (4 connected, 4 disconnected), so
    collecting 2 per class is well within the available supply.
    """

    def setUp(self):
        rng = np.random.default_rng(42)
        gen = lambda r: _generate_one_graph_uniform_p(3, r)
        self.graphs = _generate_balanced(
            n_per_class=2, graph_generator=gen, rng=rng
        )

    def test_total_count(self):
        self.assertEqual(len(self.graphs), 4)

    def test_class_balance(self):
        n_connected    = sum(1 for g in self.graphs if g.is_connected())
        n_disconnected = sum(1 for g in self.graphs if not g.is_connected())
        self.assertEqual(n_connected,    2)
        self.assertEqual(n_disconnected, 2)

    def test_no_duplicate_edge_sets(self):
        # The seen-set guarantees no two collected graphs share the same edge structure.
        edge_sets = [g.edges for g in self.graphs]
        self.assertEqual(len(set(edge_sets)), 4)


if __name__ == "__main__":
    unittest.main()
