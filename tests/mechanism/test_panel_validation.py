import unittest
from dataclasses import replace
from itertools import product

try:
    import numpy as np  # noqa:F401
except ImportError:
    raise unittest.SkipTest("run mechanism/setup.sh for the validation study") from None

from mechanism.panel.challenge import scripts
from mechanism.panel.core import Config, build, generate
from mechanism.panel.play import play
from mechanism.panel.prior import Prior, assignments, choose_script, controller, winning
from mechanism.panel.validation import audit, latent_index, shape


class Validation(unittest.TestCase):
    def test_exact_library(self):
        c = Config(4, 9, mixed=True, anchors=1)
        edges = ((0, 1), (3, 1), (2, 3))
        goal = (0, 2)
        p = Prior(edges, anchors=1)
        target = p.targets(goal)
        script = choose_script(p, p.all, edges, goal, c.horizon)
        v = winning(p, target, script, "fixed", c.horizon)
        for plan in scripts(edges, goal):
            self.assertEqual(sorted(plan), list(range(12)))
            self.assertLessEqual(
                winning(p, target, plan, "fixed", 9).bit_count(), v.bit_count()
            )
        seen = set()
        for bits in product(range(2), repeat=4):
            for ops in assignments(3, True, 1):
                t = build(c, edges, (goal,), bits, ops)
                i = latent_index(t)
                seen.add(i)
                s = play(t, controller, mode="library", anchors=1)
                self.assertEqual(s[-1].reward, (v >> i) & 1)
        self.assertEqual(seen, set(range(96)))

    def test_graph_audit(self):
        c = Config(8, 12, 6, mixed=True, anchors=1)
        t = generate(c, 120000)
        self.assertEqual(shape(t), shape(replace(t, edges=t.edges[::-1])))
        self.assertEqual(
            shape(t),
            shape(
                replace(
                    t,
                    edges=tuple(e[::-1] for e in t.edges),
                    orders=tuple(e[::-1] for e in t.orders),
                )
            ),
        )
        with_more, sequence = audit(c, 120000)
        once, _ = audit(replace(c, episodes=1), 120000)
        self.assertEqual(with_more, once)
        self.assertEqual(sequence["witness"], "111111")
        self.assertEqual(
            once["greedy"] - once["library"], once["greedy_only"] - once["library_only"]
        )

    def test_scoring_helpers(self):
        from mechanism.panel.results import decode, paired

        self.assertEqual(
            decode({"draws": "3", "masks": "0x6 0x3"}), [(0, 1), (1, 1), (1, 0)]
        )
        self.assertEqual(paired([1, 1, 1], 2), [1, 0])
        with self.assertRaises(ValueError):
            decode({"draws": "2", "masks": "0x4"})
