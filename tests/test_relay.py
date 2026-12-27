from fractions import Fraction
from itertools import product
import unittest

from relay.agents import Belief, Player, values
from relay.env import Observation, Order, World, Trial, draw, goal, move
from relay.exact import options
from relay.run import run


class Mechanics(unittest.TestCase):
    def test_rewards_and_boundaries(self):
        for c, gear, inspect, first, second in product(range(4), (-1, 1), range(3), range(2), range(2)):
            order = Order(0, 1, 0, 4, gear)
            env = Trial(World((0, c), (order, order)))
            for e in range(2):
                self.assertEqual(env.obs, Observation(1, 2, e, 0, 1, 0, 4, tickets=2-e*bool(inspect)))
                obs, r, end, done = env.step(inspect)
                self.assertEqual((obs.reading, r, end, done), ((-1, 0, c)[inspect], -4 if inspect else 0, False, False))
                obs, r, end, done = env.step(first)
                self.assertEqual((obs.gear, obs.dial, r, end, done), (gear, first, 1-first, False, False))
                obs, r, end, done = env.step(second)
                landed = (first + gear if second else -first) % 4
                self.assertEqual((r, end, done, obs is None), (8 * (landed == c), True, e == 1, e == 1))
            with self.assertRaises(RuntimeError):
                env.step(0)

    def test_invalid(self):
        env = Trial(draw(4, 2, 'even', 'bad'))
        for limit in [3, 2, 2]:
            before = env.obs
            for bad in (-1, limit, True, 0., None):
                with self.assertRaises(ValueError):
                    env.step(bad)
                self.assertEqual(before, env.obs)
            env.step(0)

    def test_noncommuting(self):
        self.assertEqual(move(move(0, 1, 1), 0, 1), 3)
        self.assertEqual(move(move(0, 0, 1), 1, 1), 1)

    def test_horizon(self):
        self.assertEqual(options((0, 1, 2, 3), 1, 5), (3, Fraction(5, 2)))
        self.assertEqual(options((0, 1, 2, 3), 2, 5), (Fraction(103, 12), 10))
        self.assertEqual(options((0, 3), 1, 1), (5, Fraction(15, 2)))

    def test_values(self):
        for p in product(range(3), repeat=4):
            for a in range(2):
                expected = 4 * (1-a) * sum(p)
                for gear in [1, 1, 1, -1]:
                    expected += 8 * max(p[move(a, b, gear)] for b in (0, 1))
                self.assertEqual(values(p)[a], expected)

    def test_masks(self):
        for shift in range(4):
            b = Belief(3)
            b.see(2, 3)
            o = Observation(3, 1, 0, 1, 2, shift, 1, phase=2, gear=-1, dial=1)
            b.feedback(o, 1, 0)
            rows = [(0,) + row for row in product(range(4), repeat=3)]
            expected = [goal(row, o) for row in rows if row[2] == 3 and goal(row, o) != 0]
            self.assertEqual(b.predict(o), tuple(expected.count(x) for x in range(4)))

    def test_independent(self):
        a = draw(4, 12, 'even', 'a')
        b = draw(4, 12, 'even', 'b')
        record = run(a, 'active', 'a')
        run(b, 'active', 'b')
        self.assertEqual(record, run(draw(4, 12, 'even', 'a'), 'active', 'a'))
        self.assertEqual(run(a, 'random', 'a'), run(a, 'random', 'a'))
        self.assertEqual(a.orders, draw(4, 12, 'odd', 'a').orders)
        with self.assertRaises(ValueError):
            Player('active', clocks=a.clocks)
