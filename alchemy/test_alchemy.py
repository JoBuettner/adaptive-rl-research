"""Integration checks. Run with alchemy/python.sh -m unittest alchemy.test_alchemy."""
import unittest
from itertools import permutations, product

from dm_alchemy import symbolic_alchemy as sa
from dm_alchemy.types import stones_and_potions as sp
from dm_alchemy.types.utils import EpisodeItems

from .agents import Player, unpack
from .oracle import solve
from .study import simulate


def small(stones, potions, level='bottleneck2'):
    source = sa.get_symbolic_alchemy_level(level, seed=3)
    source.reset()
    items = EpisodeItems([[sp.Potion(i, *p) for i, p in enumerate(potions)]],
                         [[sp.Stone(i, list(s)) for i, s in enumerate(stones)]])
    return sa.get_symbolic_alchemy_fixed(items, source._chemistry)


class AlchemyChecks(unittest.TestCase):
    def test_detour_and_consumption(self):
        env = small([(-1, 1, 1)], [(1, -1), (0, 1), (1, 1)])
        t = env.reset()
        self.assertEqual(len(unpack(t.observation['symbolic_obs'])[1]), 3)
        self.assertEqual(solve(env, True)[0], 1)
        score, commands = solve(env)
        self.assertEqual(score, 15)
        self.assertEqual(sum(env.step(a).reward for a in commands), 15)
        env.reset()
        # X+ fails before Y- and still consumes a vial.
        t = env.step(3)
        stones, potions = unpack(t.observation['symbolic_obs'])
        self.assertEqual(stones[0][1], 1)
        self.assertEqual(set(potions), {0, 2})

    def test_small_optimum_against_exhaustive_simulation(self):
        for level in ('all_fixed', 'bottleneck2'):
            env = small([(-1, 1, 1), (-1, -1, 1)], [(0, 1), (1, 1), (1, -1)], level)
            env.reset()
            target, _ = solve(env)
            best = 0
            # Every ordered subset of three vials, all stone assignments.
            for length in range(4):
                for sequence in permutations(range(3), length):
                    for allocation in product(range(2), repeat=length):
                        t = env.reset()
                        for p, s in zip(sequence, allocation):
                            t = env.step(2 + 13*s + p)
                        stones, _ = unpack(t.observation['symbolic_obs'])
                        reward = sum(env.step(1+13*s).reward for s, (_, v) in stones.items() if v>0)
                        best = max(best, reward)
            self.assertEqual(target, best)

    def test_memory_boundary(self):
        env = small([(-1, -1, -1)], [(0, 1), (0, -1)], 'all_fixed')
        for mode in ('carry', 'reset', 'sign'):
            p = Player(mode, 'test')
            obs = env.reset().observation['symbolic_obs']
            a = p.act(obs, 0, 0)
            p.act(env.step(a).observation['symbolic_obs'], 0, 1)
            self.assertEqual(len(p.signs), 2)
            p.act(obs, 1, 0)
            self.assertEqual(len(p.signs), 0 if mode=='reset' else 2)
            self.assertEqual(len(p.effects), int(mode=='carry'))
            self.assertEqual(Player(mode, 'test').signs, {})

    def test_reproducibility(self):
        a = simulate('rotated', 770201, 'carry', 'test')
        self.assertEqual(a, simulate('rotated', 770201, 'carry', 'test'))
        b = simulate('rotated', 770201, 'reset', 'test')
        self.assertEqual(a[0][0], b[0][0])
        self.assertEqual(a[2:4], b[2:4])
        self.assertEqual(len(a[0]), 10)
        self.assertTrue(all(0 <= score <= 45 for score in a[0]))
