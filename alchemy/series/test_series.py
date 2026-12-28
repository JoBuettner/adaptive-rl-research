import unittest
from functools import lru_cache
from itertools import product

from .core import BANK, Episode, Round, canonical, catalog, make, schedule
from .pressure import flipped, plan_for
from .solve import Solver
from .transfer import plans


def brute(plan):
    """Independent tiny enumeration with labeled worlds, explicit banking & reward."""
    cat = catalog("chain")
    worlds = tuple(range(0, len(cat.rules), 17))
    actual = type(cat)(cat.rules[list(worlds)], cat.effects[:, list(worlds)])
    k = len(plan) - 3
    actions = [tuple(range(-1, len(r.targets))) for r in plan]

    @lru_cache(None)
    def outcomes(t, group, slot):
        parts = {}
        for w in group:
            ep = Episode(plan, w)
            ep.turn = t
            result, score, _ = ep.step(slot)
            parts.setdefault((result, score), []).append(w)
        return tuple((score * len(ids), tuple(ids)) for (_, score), ids in parts.items())

    @lru_cache(None)
    def play(t, group, forced, can_revise):
        if t == len(plan):
            return 0
        if not forced:
            return max(
                sum(add + play(t + 1, ids, (), False) for add, ids in outcomes(t, group, a))
                for a in actions[t]
            )
        carry = sum(
            add + play(t + 1, ids, forced[1:], can_revise)
            for add, ids in outcomes(t, group, forced[0])
        )
        if can_revise:
            return max(carry, max(play(t, group, new, False) for new in product(*actions[t:k])))
        return carry

    expected = [play(0, worlds, (), False)]
    for revise in (False, True):
        expected.append(max(play(0, worlds, seq, revise) for seq in product(*actions[:k])))
    result = Solver(actual).game(plan).summary()
    return expected, [result[k] + len(worlds) * 9 for k in ("adaptive", "fixed", "revision")]


class CheckSeries(unittest.TestCase):
    def test_exact(self):
        for i in range(6):
            expected, got = brute(schedule(619 + i, 1 + i % 3))
            self.assertEqual(expected, got)

    def test_boundary(self):
        ep = make(32, 3)
        with self.assertRaises(ValueError):
            ep.step(3)
        for t in range(6):
            self.assertEqual(ep.step(-1), (0, 3 * int(t >= 3), t == 5))
        with self.assertRaises(RuntimeError):
            ep.step(0)

    def test_replay(self):
        a, b = make(33, 7), make(33, 7)
        self.assertEqual(a.plan, b.plan)
        for i in range(10):
            self.assertEqual(a.step(i % 2), b.step(i % 2))

    def test_visible(self):
        p = schedule(11, 5)
        for w in (0, 1, 88, 209):
            self.assertEqual(Episode(p, w).plan, p)
        self.assertEqual(len(set(map(tuple, catalog().effects[0]))), 144)
        self.assertEqual(
            len(set(map(tuple, catalog().effects.transpose(1, 0, 2).reshape(288, -1)))), 288
        )

    def test_independent_inputs(self):
        train, val = plans()
        a, b = ({canonical(p) for _, p in cases} for cases in (train, val))
        self.assertEqual((len(a), len(b), len(a & b)), (256, 64, 0))
        p = train[0][1]
        q = tuple(
            Round(r.color ^ 1, tuple((i + 1) % 3 for i in reversed(r.targets)), r.upgrade)
            for r in p
        )
        self.assertEqual(canonical(p), canonical(q))

    def test_nested(self):
        p = plan_for(971000, 18)
        for k in (1, 3, 5, 7):
            self.assertEqual(plan_for(971000, k), p[:k] + p[-3:])
        self.assertEqual(flipped(p)[:-3], p[:-3])
        self.assertEqual(
            sorted(r.options()[i // 6] for i, r in enumerate(p[:-3])), list(range(BANK))
        )

    def test_policy_replay(self):
        plan = schedule(8712, 4)
        s = Solver(catalog())
        g = s.game(plan)
        score = 0
        for w in range(s.n):
            ep = Episode(plan, w)
            b = s.full
            for t, row in enumerate(plan):
                a = g.opt(t, b)[1]
                obs, points, _ = ep.step(-1 if a == BANK else row.options().index(a))
                score += points
                b = next(state for state, _, v in g.children(t, b, a) if v == obs)
                self.assertTrue(b & (1 << w))
        self.assertEqual(score, g.opt(0, s.full)[0] + 9 * s.n)
