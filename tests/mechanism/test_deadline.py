import unittest
from dataclasses import replace
from itertools import product

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("run mechanism/setup.sh for the deadline audit") from None

from mechanism.generator import Config, generate
from mechanism.reference.simulator import initialize, observe, step
from mechanism.research.deadline import controller, durations, plans
from mechanism.types import Op


def replay(w, stack):
    s = initialize(w)
    agent = controller(observe(w, s), stack)
    a = next(agent, None)
    while a is not None:
        s = step(w, s, a)[0]
        if s.terminal or s.steps == 0:
            break
        try:
            a = agent.send(observe(w, s))
        except StopIteration:
            break
    return int(s.terminal)


def crossed_pairs():
    c = Config(2, 22, topology="chain", permute=False, mixed=True)
    seed = next(i for i in range(100) if generate(c, i).signature[0][2] == 1)
    for codes in product(range(4), repeat=2):
        w = generate(c, seed, codes=codes).world
        for ops in product(Op, repeat=2):
            rules = list(w.rules)
            for i, op in enumerate(ops):
                rules[i * 5 + 3] = replace(rules[i * 5 + 3], op=op)
            yield replace(w, rules=tuple(rules))


class Deadline(unittest.TestCase):
    def test_tiny(self):
        for adaptive, expected in [(False, [2, 3, 3, 4]), (True, [2, 3, 4, 4])]:
            curve = next(plans(1, 6, False, adaptive)).values
            np.testing.assert_array_equal(curve[3:], expected)

    def test_crossed_replay(self):
        worlds = list(crossed_pairs())
        self.assertEqual(len(worlds), 144)
        for adaptive in (False, True):
            stack = list(plans(2, 22, True, adaptive))
            for h in range(6, 23):
                wins = sum(replay(replace(w, horizon=h), stack) for w in worlds)
                self.assertEqual(wins, stack[-1].values[h])

    def test_unpermuted_and_shuffled(self):
        for mixed, adaptive in product((False, True), repeat=2):
            stack = list(plans(8, 88, mixed, adaptive))
            for seed in range(8):
                w = generate(Config(8, 88, mixed=mixed), seed).world
                self.assertEqual(replay(w, stack), 1)

    def test_guarantees_and_costs(self):
        for name, total in [("mixed_fixed", 86), ("mixed_adaptive", 76)]:
            counts = durations(name)
            self.assertEqual(sum(i * x for i, x in enumerate(counts)), total)
        with self.assertRaises(ValueError):
            next(plans(13, 143, True, True))
