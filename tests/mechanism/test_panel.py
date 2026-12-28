import unittest
from dataclasses import replace
from itertools import product

from mechanism.panel.core import Config, build, generate, initialize, observe, step
from mechanism.types import Op, reset, set_input, trigger


class Panel(unittest.TestCase):
    def test_validity_and_reproducibility(self):
        for seed in range(32):
            c = Config(9, 4, 10, 1, True, 6)
            a = generate(c, seed, "even")
            self.assertEqual(a, generate(c, seed, "even"))
            b = generate(c, seed, "odd")
            self.assertEqual(sum(a.settings) % 2, 0)
            self.assertEqual(sum(b.settings) % 2, 1)
            self.assertEqual(a.orders, b.orders)
            self.assertEqual(a.edges, b.edges)
            self.assertEqual(observe(a, initialize(a)), observe(b, initialize(b)))
            self.assertEqual(
                len({tuple(sorted(x)) for x in a.orders + a.edges}),
                c.episodes + c.sensors,
            )
            self.assertFalse(any(x in a.orders for x in a.edges))
            self.assertEqual(len({w.rules[:-1] for w in a.worlds}), 1)
            s = initialize(a)
            for i, seq in enumerate(a.witnesses):
                self.assertEqual(s.episode, i)
                for j, act in enumerate(seq):
                    self.assertTrue(observe(a, s).machine.mask[act])
                    s, r, end, done = step(a, s, act)
                    self.assertEqual(end, j == len(seq) - 1)
                    self.assertEqual(r, int(end))
                    self.assertEqual(done, end and i == c.episodes - 1)
            self.assertFalse(any(observe(a, s).machine.mask))
            with self.assertRaises(ValueError):
                step(a, s, 0)

    def test_indistinguishable_initial_states(self):
        c = Config(mixed=True, canonical=True)
        obs = set()
        # A complete readout of all sensors must identify the latent system.
        tables = set()
        for bits in product(range(2), repeat=3):
            for ops in product(Op, repeat=2):
                if ops == (Op.XOR, Op.XOR):
                    continue
                t = build(c, ((0, 1), (1, 2)), ((0, 2),), bits, ops)
                s = initialize(t)
                obs.add(observe(t, s))
                table = []
                for x, y in product(range(2), repeat=2):
                    v = step(t, s, set_input(0, x))[0]
                    v = step(t, v, set_input(1, y))[0]
                    for i in (2, 3):
                        table.append(step(t, v, trigger(i))[0].last_reading)
                tables.add(tuple(table))
        self.assertEqual(len(obs), 1)
        self.assertEqual(len(tables), 64)

    def test_boundaries_and_reset(self):
        c = Config(4, 4, 2, 1)
        t = build(
            c, ((0, 1), (1, 2), (2, 3)), ((0, 2), (1, 3)), (1, 0, 0, 0), (Op.AND,) * 3
        )
        s = initialize(t)
        s, r, end, done = step(t, s, trigger(5))
        self.assertEqual((r, end, done, s.machine.damaged[-1]), (0, False, False, True))
        s = step(t, s, reset(6))[0]
        self.assertEqual((s.episode, s.machine.steps, s.machine.resets), (0, 2, 0))
        self.assertFalse(any(s.machine.damaged))
        with self.assertRaises(ValueError):
            step(t, s, reset(6))
        s = step(t, s, 0)[0]
        s, r, end, done = step(t, s, trigger(3))
        self.assertEqual((r, end, done), (0, True, False))
        o = observe(t, s)
        self.assertEqual(
            (o.episode, o.order, o.last_reading, o.last_action),
            (1, (1, 3), 1, trigger(3)),
        )
        self.assertEqual((s.machine.steps, s.machine.resets), (4, 1))
        self.assertFalse(any(s.machine.bits))
        s, r, end, done = step(t, s, trigger(5))
        self.assertEqual((r, end, done), (1, True, True))

        t = build(replace(c, resets=0), t.edges, t.orders, t.settings, (Op.AND,) * 3)
        s, r, end, done = step(t, initialize(t), trigger(5))
        self.assertEqual((r, end, done, s.episode), (0, True, False, 1))
        self.assertEqual(s.last_reading, 0)

    def test_invalid_layouts(self):
        with self.assertRaises(ValueError):
            Config(3, 5, 2)
        with self.assertRaises(ValueError):
            generate(Config(), 1, "unseen")
        c = Config(4, 6, mixed=True)
        edges = ((0, 1), (1, 2), (2, 3))
        for bad, order, op in [
            (edges, (0, 2), Op.XOR),
            (edges, (2, 1), Op.AND),
            (((0, 1), (1, 2), (2, 0)), (1, 3), Op.AND),
        ]:
            with self.assertRaises(ValueError):
                build(c, bad, (order,), (0,) * 4, (op,) * 3)

    def test_long_path(self):
        c = Config(6, 20, mixed=True, anchors=1, topology="path")
        layouts = set()
        for seed in range(512):
            t = generate(c, seed)
            self.assertEqual(t.orders, ((0, 5),))
            self.assertEqual(
                [sorted(e) for e in t.edges], [[i, i + 1] for i in range(5)]
            )
            layouts.add(t.edges)
        self.assertEqual(len(layouts), 32)
        with self.assertRaises(ValueError):
            replace(c, episodes=2)
        with self.assertRaises(ValueError):
            replace(c, extra_edges=1)
