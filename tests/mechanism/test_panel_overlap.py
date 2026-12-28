import unittest
from itertools import permutations

from mechanism.panel.core import Config, generate
from mechanism.panel.overlap import signature


def brute(trial, hidden, first):
    """Enumerate all label permutations and both global axis conventions."""
    orders = trial.orders[:1] if first else trial.orders
    sensors = list(zip(trial.edges, trial.worlds[0].rules[2:-1], strict=True))

    def form(p, axis):
        def rename(edge):
            return p[edge[axis]], p[edge[1 - axis]]

        bits = sorted((p[i], x) for i, x in enumerate(trial.settings)) if hidden else []
        edges = sorted((rename(e), r.op if hidden else None) for e, r in sensors)
        return tuple(bits), tuple(edges), tuple(map(rename, orders))

    names = range(len(trial.settings))
    return min(form(p, b) for p in permutations(names) for b in (0, 1))


class Equivalence(unittest.TestCase):
    def test_isomorphism(self):
        c = Config(4, 6, 3, mixed=True, anchors=1)
        trials = [generate(c, i) for i in range(384)]
        for hidden in (False, True):
            for first in (False, True):
                # Each canonicalization must induce exactly the same partition.
                left, right = {}, {}
                for t in trials:
                    x = signature(t, hidden=hidden, first_only=first)
                    y = brute(t, hidden, first)
                    self.assertEqual(left.setdefault(x, y), y)
                    self.assertEqual(right.setdefault(y, x), x)
                self.assertLess(len(left), len(trials))

    def test_no_chords(self):
        with self.assertRaises(ValueError):
            signature(
                generate(Config(5, extra_edges=1), 0), hidden=True, first_only=True
            )
