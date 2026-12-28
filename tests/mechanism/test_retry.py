import csv
import unittest
from dataclasses import replace
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("run mechanism/setup.sh for the retry study") from None

from mechanism.panel.exact import Census, cases
from mechanism.panel.play import play
from mechanism.panel.retry import Retry
from mechanism.reference.exact import solve


def worlds(mixed, h, r):
    return [
        replace(t, worlds=(replace(t.worlds[0], resets=r),)) for t in cases(mixed, h)
    ]


class RetryCensus(unittest.TestCase):
    def test_exact_retry(self):
        path = (
            Path(__file__).resolve().parents[2] / "results/adaptation/panel/retry.csv"
        )
        with path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 120)
        for mixed in (False, True):
            c = Census(mixed)
            for active, name in ((True, "adaptive"), (False, "retry_only")):
                plan = Retry(c, active)
                for r in range(4):
                    curve = plan.best(c.all, r, False)[0]
                    if not r:
                        np.testing.assert_array_equal(
                            curve, c.value(c.all, 0) if active else c.stop(c.all, 0)
                        )
                    for h in range(3, 18):
                        row = rows[int(mixed) * 60 + r * 15 + h - 3]
                        self.assertEqual(curve[h], int(row[name]))
                        total = 0
                        for t in worlds(mixed, h, r):
                            trace = play(t, plan.policy)
                            total += trace[-1].reward
                            if not active:
                                self.assertFalse(
                                    any(e.action in (8, 11) for e in trace)
                                )
                        self.assertEqual(total, curve[h])
                plan.best.cache_clear()

    def test_independent_primitive(self):
        c = Census(False)
        plan = Retry(c)
        results = solve([t.worlds[0] for t in worlds(False, 4, 1)])
        self.assertEqual(plan.best(c.all, 1, False)[0, 4], results["adaptive"])
        for a, v in plan.options(c.all, 0, 1, False, 4):
            self.assertEqual(results["first"][a], v)
