import unittest

from mechanism.generator import Config, generate
from mechanism.reference.exact import solve
from mechanism.reference.simulator import initialize, observe
from mechanism.study import play


class Generation(unittest.TestCase):
    def test_exact(self):
        for d, h, r in [(False, 5, 0), (True, 7, 1)]:
            worlds = [
                generate(Config(1, h, r, d), 17, codes=[k]).world for k in range(4)
            ]
            values = solve(worlds)
            self.assertEqual(
                (values["blind"], values["fixed"], values["adaptive"]), (1 + r, 3, 4)
            )
            self.assertEqual(sum(play(w, "fixed")[0] for w in worlds), 3)
            self.assertEqual(sum(play(w, "adaptive")[0] for w in worlds), 4)

    def test_worlds(self):
        for topology in ("chain", "parallel", "random"):
            for seed in range(32):
                c = Config(4, 25, 1, True, topology)
                i = generate(c, seed, "even")
                j = generate(c, seed, "odd")
                self.assertEqual(i, generate(c, seed, "even"))
                self.assertNotEqual(i.signature, j.signature)
                self.assertEqual(
                    observe(i.world, initialize(i.world)),
                    observe(j.world, initialize(j.world)),
                )
                self.assertTrue(play(i.world, "adaptive")[0])
                self.assertTrue(play(j.world, "entropy")[0])

    def test_order_and_reset(self):
        w = generate(Config(2, 10, 0, False, "chain", False), 1, codes=[0, 0]).world
        from mechanism.reference.simulator import step
        from mechanism.types import trigger

        self.assertTrue(step(w, initialize(w), trigger(9))[0].damaged[9])
        self.assertTrue(play(w, "memory")[0])
        w = generate(Config(1, 7, 1, True), 1, codes=[1]).world
        self.assertGreater(play(w, "memory")[0], play(w, "forget")[0])
