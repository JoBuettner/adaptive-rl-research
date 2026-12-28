"""Small exact checks. Build scratch/chem/pair and tables.npz first."""

import itertools
import unittest

import numpy as np
from dm_alchemy.types import graphs, utils
from dm_alchemy.types import stones_and_potions as sp

from .pairs import ROOT, compare, compute, problem, transitions
from .tables import replay, sa, unpack


def fixture(swap, probe, target):
    # A minus vial targets X or Y. Next trial has the opposite vial.
    mapping = sp.PotionMap([1, 0, 2] if swap else [0, 1, 2], [1, 1, 1])
    graph = graphs.create_graph_from_constraint(graphs.no_bottleneck_constraints()[0])
    chem = utils.Chemistry(mapping, sp.StoneMap(np.ones(3, int)), graph, np.eye(3))
    vials = [[mapping.apply(sp.PerceivedPotion(0, direction))] for direction in [-1, 1]]
    stones = [[sp.latent_stone_from_index(i) for i in row] for row in [[5], [6, 5]]]
    items = utils.EpisodeItems(vials, stones)
    env = sa.get_symbolic_alchemy_fixed(items, chem)
    t = env.reset()
    initial = t.observation["symbolic_obs"].tobytes()
    scores = []
    changed = False
    for trial in range(2):
        score = 0
        for step in range(20):
            obs, pots = unpack(t.observation["symbolic_obs"])
            if step == 0 and (trial or probe):
                if trial:
                    assert pots == {0: 1}
                    slot = target if target is not None else int(not changed)
                else:
                    assert pots == {0: 0}
                    slot = 0
                action = 2 + 13 * slot
            else:
                action = next((1 + 13 * i for i, (_, v) in obs.items() if v > 0), 0)
            t = env.step(action)
            score += t.reward
            if trial == step == 0:
                changed = probe and unpack(t.observation["symbolic_obs"])[0][0][1] < 0
        scores.append(score)
    assert t.last()
    return initial, scores


def brute(t, st, pots, cap):
    # Independent exhaustive enumeration with labeled stones, including wasted actions.
    def bank(s):
        return sum([0, 0, 1, 15][int(x).bit_count()] for x in s)

    def visit(a, b, p, steps, known):
        best = [bank(a) + bank(b), -1] if not known else [-1, bank(a) + bank(b)]
        if not steps:
            return best
        for i, k in itertools.product(range(len(a)), range(len(p))):

            def after(s, m, i=i, k=k):
                return s[:i] + (t[m, s[i], p[k]],) + s[i + 1 :]

            x, y = after(a, 0), after(b, 1)
            rem = p[:k] + p[k + 1 :]
            if x != y and not known:
                total = 0
                for m, start in enumerate((x, y)):

                    def single(s, v, left, m=m):
                        score = bank(s)
                        if left:
                            for j, u in itertools.product(range(len(s)), range(len(v))):
                                nxt = s[:j] + (t[m, s[j], v[u]],) + s[j + 1 :]
                                score = max(score, single(nxt, v[:u] + v[u + 1 :], left - 1))
                        return score

                    total += single(start, rem, steps - 1)
                best[1] = max(best[1], total)
            else:
                best = list(map(max, best, visit(x, y, rem, steps - 1, known)))
        return best

    return visit(st, st, pots, cap, False)


class Checks(unittest.TestCase):
    def test_microprobe(self):
        results = [fixture(b, True, None) for b in (False, True)]
        self.assertEqual(results[0][0], results[1][0])
        self.assertEqual([x[1] for x in results], [[0, 16], [1, 16]])
        for i in (0, 1):
            values = [fixture(b, False, i)[1] for b in (False, True)]
            self.assertEqual(np.mean(values, axis=0).tolist(), [1, 9])
        self.assertEqual(compare(np.array([[2, 1, 1, 1], [4, 18, 16, 16]])), (10, 16.5, 17))

    def test_exhaustive(self):
        db = dict(np.load(ROOT / "tables.npz"))
        rng = np.random.default_rng(59)
        cases = []
        for _ in range(50):
            t = np.array([transitions(db, rng.integers(48), rng.integers(109)) for _ in range(2)])
            st = tuple(rng.integers(8, size=3))
            p = tuple(rng.integers(6, size=3))
            line = problem(t, [st], [np.bincount(p, minlength=6)])
            cases.append((line, t, st, p))
        for cap in (1, 2, 3):
            values = compute([case[0] for case in cases], cap)
            for (_, t, st, p), v in zip(cases, values):
                self.assertEqual(brute(t, st, p, cap), v[:2].tolist())

    def test_slots(self):
        db = dict(np.load(ROOT / "tables.npz"))
        for i in range(4):
            self.assertEqual(replay(i, db), replay(i, db))


if __name__ == "__main__":
    unittest.main()
