"""Tests for construct_hard_test_distribution and sample_hard_test_set.

Run from src/:
    /home/blaze/.venvs/pennylane/bin/python3 tests/test_hard_distribution.py
"""

import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from data import (
    DatasetSpec,
    GeneratorType,
    _diameter,
    _edge_count,
    construct_hard_test_distribution,
    generate_dataset,
    sample_hard_test_set,
)


class TestConstructHardDistribution(unittest.TestCase):
    """n=4 universe: 64 graphs, 38 connected (diameters 1,2,3), 26 disconnected."""

    N_NODES = 4
    WEIGHTS = {2: 0.3, 3: 0.7}

    def setUp(self):
        # Use a fresh copy each time so per-test asserts on the input dict
        # don't leak across test cases.
        self.weights = dict(self.WEIGHTS)
        self.q_conn, self.q_disc = construct_hard_test_distribution(self.N_NODES, self.weights)

    def test_class_balance(self):
        self.assertAlmostEqual(sum(self.q_conn.values()),  0.5, places=9)
        self.assertAlmostEqual(sum(self.q_disc.values()), 0.5, places=9)

    def test_input_not_mutated(self):
        # Regression: previous version normalized in place.
        self.assertEqual(self.weights, self.WEIGHTS)

    def test_diameter_marginal(self):
        # Among connected graphs, q must match the target diameter weights
        # (normalized over the diameters listed in weights).
        weight_sum = sum(self.WEIGHTS.values())
        for d, w in self.WEIGHTS.items():
            mass = sum(p for g, p in self.q_conn.items() if _diameter(g) == d)
            self.assertAlmostEqual(mass / 0.5, w / weight_sum, places=9,
                                   msg=f"diameter {d}: q(d)/0.5 != target weight")

    def test_diameters_outside_weights_have_zero_mass(self):
        # n=4 connected graphs have diameters {1, 2, 3}. Weights cover {2, 3},
        # so diameter 1 (the triangle-extended K4) must get zero mass.
        for g, p in self.q_conn.items():
            if _diameter(g) not in self.WEIGHTS:
                self.assertEqual(p, 0.0)

    def test_edge_marginal_is_closer_than_uniform_baseline(self):
        # Class-matched edge marginal is approximate (per-bin renormalization
        # over reachable edge counts). The TV distance between the per-class
        # edge marginals should still be much smaller than the TV distance
        # between the unweighted (per-class uniform) edge marginals — i.e.,
        # the construction visibly pulls the two distributions together.
        n_conn = sum(1 for g in self.q_conn)
        n_disc = sum(1 for g in self.q_disc)

        def tv(p_dict_a: dict, p_dict_b: dict) -> float:
            ecs = {_edge_count(g) for g in p_dict_a} | {_edge_count(g) for g in p_dict_b}
            return 0.5 * sum(
                abs(sum(p for g, p in p_dict_a.items() if _edge_count(g) == ec)
                  - sum(p for g, p in p_dict_b.items() if _edge_count(g) == ec))
                for ec in ecs
            )

        # Compare q (each summing to 0.5 in its class) — normalize to 1 within class for fair TV.
        q_conn_norm = {g: p / 0.5 for g, p in self.q_conn.items()}
        q_disc_norm = {g: p / 0.5 for g, p in self.q_disc.items()}
        uniform_conn = {g: 1.0 / n_conn for g in self.q_conn}
        uniform_disc = {g: 1.0 / n_disc for g in self.q_disc}

        tv_hard    = tv(q_conn_norm,  q_disc_norm)
        tv_uniform = tv(uniform_conn, uniform_disc)
        self.assertLess(tv_hard, tv_uniform,
                        msg=f"hard TV={tv_hard:.4f} should beat uniform TV={tv_uniform:.4f}")

    def test_returned_dicts_partition_supported_universe(self):
        # No graph appears in both dicts.
        self.assertEqual(set(self.q_conn) & set(self.q_disc), set())
        # Every supported graph is in exactly one class.
        for g in self.q_conn:
            self.assertTrue(g.is_connected())
        for g in self.q_disc:
            self.assertFalse(g.is_connected())


class TestConstructAsymmetricWeights(unittest.TestCase):
    """Single-diameter weight: all connected mass must land on that diameter."""

    def test_single_diameter(self):
        q_conn, _ = construct_hard_test_distribution(4, {3: 1.0})
        for g, p in q_conn.items():
            if p > 0:
                self.assertEqual(_diameter(g), 3)


class TestSampleHardTestSet(unittest.TestCase):
    """sample_hard_test_set produces an even, distinct, class-balanced sample."""

    def test_balanced_and_distinct(self):
        rng = np.random.default_rng(0)
        samples = sample_hard_test_set(
            n_nodes=4,
            n_samples=8,
            target_diameter_weights={2: 0.5, 3: 0.5},
            rng=rng,
        )
        self.assertEqual(len(samples), 8)
        n_conn = sum(1 for g in samples if g.is_connected())
        n_disc = len(samples) - n_conn
        self.assertEqual(n_conn, 4)
        self.assertEqual(n_disc, 4)
        # Without replacement: edge lists are unique.
        self.assertEqual(len({g.edges for g in samples}), len(samples))

    def test_odd_n_samples_rejected(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(AssertionError):
            sample_hard_test_set(
                n_nodes=4,
                n_samples=7,
                target_diameter_weights={2: 1.0},
                rng=rng,
            )


class TestHardSamplerN6(unittest.TestCase):
    """End-to-end check on n=6 (universe size 2^15 = 32768).

    Runs `generate_dataset` with a HARD_TEST spec, asserts class balance
    and that the empirical diameter mix on the connected side tracks the
    requested target, and prints the per-class edge-count distribution for
    visual inspection.
    """

    N_NODES = 6
    WEIGHTS = {3: 0.3, 4: 0.4, 5: 0.3}
    N_TEST  = 1000   # 500 per class — large enough for stable empirical distros
    SEED    = 12345

    @classmethod
    def setUpClass(cls):
        spec = DatasetSpec(
            name="n6_hard_test_check",
            n_nodes=cls.N_NODES,
            n_train=0, n_test=cls.N_TEST,
            generator=GeneratorType.HARD_TEST,
            generator_params={"target_diameter_weights": cls.WEIGHTS},
            seed=cls.SEED,
        )
        _, test_ds, _ = generate_dataset(spec)
        cls.graphs = test_ds.graphs

    def test_class_balance(self):
        n_conn = sum(1 for g in self.graphs if g.is_connected())
        n_disc = len(self.graphs) - n_conn
        self.assertEqual(n_conn, self.N_TEST // 2)
        self.assertEqual(n_disc, self.N_TEST // 2)

    def test_diameter_distribution_matches_target(self):
        diameters = Counter(_diameter(g) for g in self.graphs if g.is_connected())
        n_conn = sum(diameters.values())
        weight_sum = sum(self.WEIGHTS.values())

        print(f"\n[n6 HARD_TEST] Diameter distribution among connected (n={n_conn}):")
        for d in sorted(set(diameters) | set(self.WEIGHTS)):
            empirical = diameters[d] / n_conn
            target    = self.WEIGHTS.get(d, 0.0) / weight_sum
            print(f"  d={d}: empirical={empirical:.4f}  target={target:.4f}  diff={empirical-target:+.4f}")

        for d, w in self.WEIGHTS.items():
            empirical = diameters[d] / n_conn
            target    = w / weight_sum
            self.assertAlmostEqual(empirical, target, delta=0.05,
                                   msg=f"diameter {d}: empirical {empirical:.4f} vs target {target:.4f}")

    def test_log_edge_count_distributions(self):
        conn_counter = Counter(_edge_count(g) for g in self.graphs if g.is_connected())
        disc_counter = Counter(_edge_count(g) for g in self.graphs if not g.is_connected())
        n_conn = sum(conn_counter.values())
        n_disc = sum(disc_counter.values())
        max_ec = self.N_NODES * (self.N_NODES - 1) // 2

        print(f"\n[n6 HARD_TEST] Edge-count distribution per class "
              f"(n_conn={n_conn}, n_disc={n_disc}):")
        print(f"  {'ec':>3} | {'p(connected)':>14} | {'p(disconnected)':>16}")
        print(f"  {'-'*3} | {'-'*14} | {'-'*16}")
        for ec in range(max_ec + 1):
            p_conn = conn_counter[ec] / n_conn
            p_disc = disc_counter[ec] / n_disc
            print(f"  {ec:>3} | {p_conn:>14.4f} | {p_disc:>16.4f}")


if __name__ == "__main__":
    unittest.main()
