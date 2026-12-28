import unittest

try:
    import flax  # noqa: F401
except ImportError:
    raise unittest.SkipTest("run mechanism/setup.sh for PPO checks") from None

import numpy as np

from mechanism.generator import Config, generate
from mechanism.research.diagnose import audit, cases
from mechanism.research.locality import compile_traces, replay
from mechanism.training.data import bank


class Locality(unittest.TestCase):
    def test_public_schedule(self):
        _, worlds = cases(1)
        seq = {
            "0": [8, 11, 14],
            "1": [8, 11, 4, 14],
            "2": [8, 1, 11, 14],
            "3": [8, 1, 11, 4, 14],
        }
        table = compile_traces(worlds, seq)
        for seed in range(16):
            w = generate(Config(8, 40), seed).world
            self.assertEqual(replay(w, table), 1)
        seq["2"] = [11, 8, 1, 14]
        with self.assertRaises(ValueError):
            compile_traces(worlds, seq)

    def test_order_and_setting_failures(self):
        _, worlds = cases(2)
        self.assertEqual(audit(worlds["00"], [29] * 10)["failure"], "order")
        self.assertEqual(audit(worlds["10"], [14] * 10)["failure"], "setting")
        with self.assertRaises(AssertionError):
            audit(worlds["00"], [14])

    def test_complete_ordered_pool(self):
        c, worlds = cases(2)
        pool = bank(c, 10000, 512, "census")
        expected = [[w.rules[j].required[:2] for j in (4, 9)] for w in worlds.values()]
        np.testing.assert_array_equal(pool.required[:, 4::5, :2], expected)
        with self.assertRaises(ValueError):
            bank(Config(), 0, 1, "census")
