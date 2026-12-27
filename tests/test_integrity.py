from itertools import product
from random import Random
import unittest

from relay.agents import Player, PUBLIC, PRIVILEGED, Belief, values
from relay.controls import assignments, triangle, Monitor, Histogram, fit
from relay.env import Trial, Observation, Order, World, actions, draw, goal
from relay.run import interact, run
from relay.study import MATCHED


class Integrity(unittest.TestCase):
    def test_public_boundary(self):
        # Same tape prefix, different rules, gear and future. No scan. No hidden ID.
        a = Order(1, 2, 1, 4, 1, 16)
        b = a._replace(gear=-1)
        left = Trial(World((0, 3, 0), (a, a)))
        right = Trial(World((0, 2, 2), (b, b)))
        self.assertEqual(left.obs, right.obs)
        self.assertEqual(left.obs._fields, ('n', 'horizon', 'episode', 'src', 'dst', 'shift',
                                           'fee', 'phase', 'reading', 'dial', 'gear', 'tickets', 'bounty'))
        self.assertTrue(all(type(x) is int for x in left.obs))
        self.assertEqual(left.step(0), right.step(0))
        self.assertEqual(actions(left.obs), actions(right.obs))
        x, y = left.step(1), right.step(1)
        self.assertEqual(x.obs, y.obs._replace(gear=1))
        self.assertEqual(x.reward, y.reward)
        self.assertEqual(actions(x.obs), actions(y.obs))
        self.assertEqual(left.step(0).reward, 0)
        self.assertEqual(right.step(0).reward, 0)

    def test_tickets(self):
        env = Trial(draw(4, 3, 'even', 'tickets'))
        for i in [1, 0]:
            self.assertEqual(env.step(2).obs.tickets, i)
            env.step(1)
            env.step(0)
        self.assertEqual(list(actions(env.obs)), [0])
        with self.assertRaises(ValueError):
            env.step(1)
        self.assertEqual(env.obs.tickets, 0)

    def test_split(self):
        for n in (4, 6):
            even, odd = (set(assignments(n, x)) for x in ('even', 'odd'))
            self.assertFalse(even & odd)
            self.assertEqual(len(even), len(odd))
            self.assertEqual(len(even | odd), 4 ** n)
            for i in range(1, n+1):
                for support in (even, odd):
                    self.assertEqual(len({x[:i] + x[i+1:] for x in support}), 4 ** (n-1))
            for i in range(32):
                a, b = [draw(n, 12, split, f'test/{i}') for split in ('even', 'odd')]
                self.assertEqual(a.orders, b.orders)
                self.assertIn(a.clocks, even)
                self.assertIn(b.clocks, odd)

    def test_replay_in_parallel(self):
        worlds = [draw(4, 12, 'even', f'parallel/{i}') for i in range(4)]
        rng = Random(31)
        commands = [[rng.randrange(3) if j in (0, 3) else rng.randrange(2) if j%3 else 0
                     for j in range(36)] for _ in worlds]
        solo = []
        for w, tape in zip(worlds, commands):
            env = Trial(w)
            solo.append([env.step(a) for a in tape])
        envs = list(map(Trial, worlds))
        for j in range(36):
            for i in reversed(range(4)):
                self.assertEqual(envs[i].step(commands[i][j]), solo[i][j])

    def test_all_policies(self):
        for i in range(12):
            w = draw(4, 12, 'even', f'policies/{i}')
            for name in PUBLIC + PRIVILEGED:
                result = run(w, name, str(i))
                self.assertEqual(len(result.moves), 24)
                self.assertLessEqual(12-result.scans.count('0'), 2)
                self.assertTrue(all(-5 <= x <= 17 for x in result.scores))
                if name in MATCHED:
                    self.assertEqual(result.scans.count('0'), 10)
            self.assertEqual(run(w, 'active', 'a'), interact(w, Monitor()))
            self.assertEqual(run(w, 'active', 'b').scores[0], run(w, 'reset', 'a').scores[0])
            self.assertEqual(run(w, 'never_reset', 'a'), run(w, 'coupon', 'a'))

    def test_training_frozen(self):
        counts = fit(4, 0)
        before = counts.copy()
        interact(draw(4, 12, 'even', 'eval'), Histogram(counts=counts))
        self.assertEqual(before, counts)
        self.assertEqual(counts, fit(4, 0))

    def test_posterior_matches_enumeration(self):
        for i in range(12):
            w = draw(4, 12, 'even', f'posterior/{i}')
            player = Player('active')
            candidates = [(0,) + row for row in product(range(4), repeat=4)]
            env = Trial(w)
            while env.obs:
                o = env.obs
                a = player.act(o)
                nxt = env.step(a)
                player.learn(o, a, nxt.reward)
                if o.phase == 0 and a:
                    index = (o.src, o.dst)[a-1]
                    candidates = [x for x in candidates if x[index] == nxt.obs.reading]
                if o.phase == 2:
                    dial = (o.dial + o.gear if a else -o.dial) % 4
                    candidates = [x for x in candidates if (goal(x, o) == dial) == bool(nxt.reward)]
                if o.phase:
                    self.assertIn(w.clocks, candidates)
                    expected = [goal(x, o) for x in candidates]
                    self.assertEqual(player.belief.predict(o), tuple(expected.count(x) for x in range(4)))

    def test_gain_and_planning(self):
        for bounty in [4, 8, 16]:
            o = Observation(4, 12, 0, 0, 1, 2, 1, bounty=bounty)
            self.assertEqual(list(Belief(4).gains(o)), [(0, 1), (bounty * 0.625 - 0.5, 4)])
            for code in range(4):
                p = tuple(int(i == code) for i in range(4))
                self.assertEqual(max(values(p, bounty)),
                                 (4 if code < 2 else 0) + bounty * (4 if code in (0, 3) else 3))

    def test_composition(self):
        self.assertEqual(triangle((0, 0, 0, 1, 1), True), (1, 0, 2))
        self.assertEqual(triangle((0, 0, 0, 0, 0), False), (0.25, 0.75, 2))

    def test_input_invariants(self):
        order = Order(0, 1, 0, 1, 1)
        for invalid in [order._replace(src=1), order._replace(gear=0),
                        order._replace(dst=-1), order._replace(bounty=5)]:
            with self.assertRaises(ValueError):
                Trial(World((0, 1), (invalid,)))
        with self.assertRaises(ValueError):
            Trial(World((2, 1), (order,)))
        with self.assertRaises(ValueError):
            Trial(World((0, 1), ()))
