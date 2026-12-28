import unittest

from mechanism.panel.core import Config, Observation
from mechanism.panel.evaluate import evaluate, summary
from mechanism.types import reset, trigger


class PublicEvaluation(unittest.TestCase):
    def test_paired(self):
        c = Config(4, 6, 3, resets=1)
        starts = []

        def deliver(obs):
            self.assertIsInstance(obs, Observation)
            starts.append(obs)
            # Spend one physical reset each order before trying to deliver.
            while True:
                obs = yield reset(c.sensors + 3)
                obs = yield trigger(c.sensors + 2)

        rows = list(evaluate(c, range(16), {"a": deliver, "b": deliver}))
        self.assertEqual(len(rows), 32)
        self.assertTrue(all(o.episode == 0 and o.last_action == -1 for o in starts))
        self.assertEqual(starts[::2], starts[1::2])
        for r in rows:
            self.assertEqual((r["steps"], r["readings"], r["resets"]), (6, 0, 3))
        for s in summary(reversed(rows), "a"):
            self.assertEqual((s["difference"], s["half_width"]), (0, 0))
            self.assertEqual(len(s["per_order"]), 3)
            self.assertEqual(sum(s["per_order"]), s["score"])
        with self.assertRaises(ValueError):
            list(summary(rows[1:], "a"))
        with self.assertRaises(ValueError):
            list(evaluate(c, [1, 1], {"a": deliver}))

    def test_controls(self):
        try:
            from mechanism.panel.evaluate import references
            from mechanism.panel.orders import evaluate as legacy
        except ModuleNotFoundError as e:
            if e.name != "numpy":
                raise
            self.skipTest("these reference agents use NumPy")
        from mechanism.panel.core import generate

        c = Config(4, 6, 3, mixed=True, anchors=1)
        for row in evaluate(c, [0, 1], references(c)):
            ref = legacy(generate(c, row["seed"]), c, row["policy"], row["seed"])
            self.assertEqual((row["orders"], row["steps"], row["readings"]), ref)
