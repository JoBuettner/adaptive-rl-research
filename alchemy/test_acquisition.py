"""Public diagnostic tests under the pinned simulator."""

import unittest
from itertools import product

import numpy as np

from .agents import unpack
from .choice import execute, fixture, make
from .occurrence import equivalence


class CheckChoice(unittest.TestCase):
    def test_inventory_and_cue(self):
        for rev, order, final in product(range(2), repeat=3):
            starts = [set(), set(), set()]
            for route, axis in product(range(2), repeat=2):
                env = fixture(route, axis, rev, order, final, "useful")
                t = env.reset()
                for trial in range(3):
                    starts[trial].add(t.observation["symbolic_obs"].tobytes())
                    for step in range(20):
                        t = env.step(2 if step == 0 else 0)
                        if step == 0:
                            stones, potions = unpack(t.observation["symbolic_obs"])
                            self.assertFalse(potions)
                            if trial == 0:
                                self.assertEqual(stones[0][1], 1 if route == 1 - rev else -1)
                self.assertTrue(t.last())
            self.assertEqual([len(s) for s in starts], [1] * 3)

    def test_exact(self):
        for cond, expect in [
            ("useful", [11.5, 14.75, 14.75, 18, 18, 18.5]),
            ("redundant", [11.5, 11.25, 11.25, 11.5, 11, 11.5]),
            ("short", [2.5, 2.25, 2.25, 2.5, 2, 2.5]),
        ]:
            totals = []
            for route, axis in product(range(2), repeat=2):
                env = fixture(route, axis, 0, 1, 0, cond)
                totals.append(
                    [
                        sum(execute(env, cond, n, axis if n == "supplied" else None)[0])
                        for n in ("bank", "X", "Y", "adaptive", "always", "supplied")
                    ]
                )
            np.testing.assert_equal(np.mean(totals, axis=0), expect)

    def test_repeat(self):
        a, b = [make(140) for _ in range(2)]
        self.assertEqual(execute(a, "useful", "adaptive"), execute(b, "useful", "adaptive"))

    def test_disjoint(self):
        out = equivalence(dict(np.load("scratch/chem/tables.npz")))
        self.assertEqual(out["view_sets"], 32)
        self.assertEqual(out["common_transitions"], 0)
        self.assertEqual(out["labeled_train"] + out["labeled_held"], 48 * 109)
