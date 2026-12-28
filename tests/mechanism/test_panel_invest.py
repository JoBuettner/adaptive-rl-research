import unittest
from functools import cache
from itertools import permutations, product

try:
    from mechanism.panel.invest import EDGES, GOALS, MODES, Planner, config, replay
except ModuleNotFoundError as e:
    if e.name != "numpy":
        raise
    raise unittest.SkipTest("run mechanism/setup.sh for the census") from None

from mechanism.panel.core import build, initialize, step
from mechanism.types import Op, set_input, trigger


def primitive(c, mode):
    """Independent Bellman check. Bits are complete trials including future goals."""
    ops = [(Op.AND,) * 3]
    if c.mixed:
        ops = [o for o in product(Op, repeat=3) if o.count(Op.XOR) == 2]
    all_trials = [
        build(c, EDGES, goals, bits, gates)
        for goals in permutations(GOALS, c.episodes)
        for bits in product(range(2), repeat=4)
        for gates in ops
    ]
    requests = [[0] * 3 for _ in range(c.episodes)]
    correct = [[0] * 4 for _ in range(3)]
    sensors = [[0] * 3 for _ in range(4)]
    for i, t in enumerate(all_trials):
        for j, g in enumerate(t.orders):
            requests[j][GOALS.index(g)] |= 1 << i
        for xy in range(4):
            s = initialize(t)
            for k, v in enumerate(divmod(xy, 2)):
                s = step(t, s, set_input(k, v))[0]
            for k in range(3):
                if step(t, s, trigger(k + 2))[0].last_reading:
                    sensors[xy][k] |= 1 << i
            for g, (x, y) in enumerate(GOALS):
                if (t.settings[x], t.settings[y]) == divmod(xy, 2):
                    correct[g][xy] |= 1 << i

    @cache
    def advance(b, i):
        if not b or i == c.episodes:
            return 0
        return sum(
            solve(b & mask, i, g, 0, c.horizon)[0]
            for g, mask in enumerate(requests[i])
            if b & mask
        )

    @cache
    def solve(b, i, g, xy, left):
        if not left:
            return advance(b, i + 1), 0
        hit = b & correct[g][xy]
        wins = hit.bit_count()
        choices = [(wins + advance(hit, i + 1) + advance(b ^ hit, i + 1), wins)]
        for p in (xy & 1, xy | 2, xy & 2, xy | 1):
            choices.append(solve(b, i, g, p, left - 1))
        for mask in sensors[xy]:
            branches = [
                solve(part, i, g, xy, left - 1)
                for part in (mask & b, ~mask & b)
                if part
            ]
            choices.append(tuple(map(sum, zip(*branches))))
        if mode == "each" or (mode == "first" and i == 0):
            return max(choices, key=lambda x: x[::-1])
        return max(choices)

    result = [solve(m, 0, g, 0, c.horizon) for g, m in enumerate(requests[0])]
    solve.cache_clear()
    advance.cache_clear()
    return result


class Investment(unittest.TestCase):
    def test_exact(self):
        for anchor, e, h in [(False, 3, 3), (False, 2, 4), (True, 2, 3)]:
            c = config(anchor, h, e)
            planner = Planner(c)
            for mode in MODES:
                self.assertEqual(
                    [planner.summary(mode, g)[:2] for g in range(3)], primitive(c, mode)
                )

    def test_timeout_reading(self):
        planner = Planner(config(False, 3, 3))
        data = [replay(planner, "plan", g) for g in range(3)]
        self.assertEqual(sum(r["total"] for r in data), 175)
        self.assertGreater(sum(r["last_reads"] for r in data), 0)
        self.assertEqual(sum(planner.summary("each", g)[0] for g in range(3)), 174)

    def test_investment_after_dark_bc_on_ac(self):
        for e, expected in [(1, (14, 14, 13)), (2, (75, 20, 8)), (3, (148, 20, 8))]:
            solver = Planner(config(True, 3, e))
            b = solver.prior.all & ~solver.prior.queries[4]
            self.assertEqual(b.bit_count(), 48)
            self.assertEqual(solver.value(b, 0, 6, 0, 2, "plan"), expected)
            if e == 3:
                self.assertEqual(solver.value(b, 0, 6, 0, 2, "each"), (147, 28, 13))
