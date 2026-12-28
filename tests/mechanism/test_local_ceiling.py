import unittest
from collections import Counter, defaultdict
from itertools import product

from mechanism.panel.core import Config, generate
from mechanism.panel.locality import ceiling, components
from mechanism.types import Op


def brute(edges, order, anchors):
    """Enumerate local truth tables without component or flip arguments."""
    by_table = defaultdict(Counter)
    n = 1 + max(max(e) for e in edges)
    for bits in product(range(2), repeat=n):
        for ops in product(Op, repeat=len(edges)):
            k = sum(op != Op.XOR for op in ops)
            if k == 0 or (anchors is not None and k != anchors):
                continue
            table = []
            for (i, j), op in zip(edges, ops):
                if i not in order and j not in order:
                    continue
                for x, y in product(range(2), repeat=2):
                    a, b = x == bits[i], y == bits[j]
                    table.append((a and b, a or b, a != b)[op])
            by_table[tuple(table)][bits[order[0]], bits[order[1]]] += 1
    return sum(max(v.values()) for v in by_table.values()) / sum(
        sum(v.values()) for v in by_table.values()
    )


class LocalCeiling(unittest.TestCase):
    def test_exact_tables(self):
        edges = ((0, 1), (1, 2), (2, 3), (3, 4))
        for order in ((0, 2), (0, 3), (0, 4), (1, 3)):
            counts = components(edges, order, 1)
            for k in (None, 1, 2, 4):
                self.assertAlmostEqual(
                    ceiling(len(edges), counts, k), brute(edges, order, k)
                )
                self.assertEqual(ceiling(len(edges), components(edges, order, 4), k), 1)

    def test_prior(self):
        with self.assertRaises(ValueError):
            Config(anchors=1)
        with self.assertRaises(ValueError):
            Config(mixed=True, anchors=0)
        observed = set()
        for seed in range(100):
            base = generate(Config(8, mixed=True), seed)
            one = generate(Config(8, mixed=True, anchors=1), seed)
            self.assertEqual(
                (base.settings, base.edges, base.orders),
                (one.settings, one.edges, one.orders),
            )
            self.assertEqual(sum(r.op != Op.XOR for r in one.worlds[0].rules[2:-1]), 1)
            observed.update(
                (i, r.op)
                for i, r in enumerate(one.worlds[0].rules[2:-1])
                if r.op != Op.XOR
            )
        self.assertEqual(len(observed), 14)
