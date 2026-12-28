import unittest
from random import Random

try:
    import jax
except ImportError:
    raise unittest.SkipTest("run mechanism/setup.sh for JAX checks") from None
import numpy as np

from mechanism import simulator as sim
from mechanism.examples import EXAMPLES, REPLAYS
from mechanism.generator import Config, generate
from mechanism.reference import simulator as ref


class Accelerated(unittest.TestCase):
    def compare(self, worlds, plans):
        w = sim.pack(worlds)
        scalar = [ref.initialize(world) for world in worlds]
        batch = sim.init_batch(w)
        transition = jax.jit(sim.step_batch)
        observe = jax.jit(sim.observe_batch)
        rng = Random(153)
        for t in range(max(world.horizon for world in worlds)):
            obs = jax.device_get(observe(w, batch))
            actions = []
            for j, (world, s) in enumerate(zip(worlds, scalar)):
                o = ref.observe(world, s)
                self.assertEqual(list(obs.mask[j]), list(o.mask))
                if not any(o.mask):
                    actions.append(-1)
                    continue
                actions.append(
                    plans[j][t]
                    if t < len(plans[j])
                    else rng.choice([i for i, v in enumerate(o.mask) if v])
                )
            before = scalar.copy()
            batch, r, done, timeout = transition(w, batch, np.array(actions, np.int32))
            result = jax.device_get(batch)
            for i, (world, a) in enumerate(zip(worlds, actions)):
                if a >= 0:
                    scalar[i], reward, term, trunc = ref.step(world, before[i], a)
                    self.assertEqual((r[i], done[i], timeout[i]), (reward, term, trunc))
                else:
                    self.assertEqual(r[i], 0)
                s = scalar[i]
                self.assertEqual(tuple(result.bits[i]), s.bits)
                self.assertEqual(tuple(result.damaged[i]), s.damaged)
                self.assertEqual(
                    (result.steps[i], result.resets[i], result.previous[i]),
                    (s.steps, s.resets, s.previous),
                )

    def test_examples(self):
        for name, make in EXAMPLES.items():
            self.compare([make()] * 2, [REPLAYS[name], ()])

    def test_batch_isolation(self):
        cases = [generate(Config(3, 30, 3, bool(i % 2)), i) for i in range(96)]
        self.compare(
            [i.world for i in cases],
            [i.witness if j % 5 == 0 else () for j, i in enumerate(cases)],
        )

    def test_no_hidden_bits(self):
        worlds = [generate(Config(), 3, codes=[k]).world for k in range(4)]
        w = sim.pack(worlds)
        for x in jax.tree.leaves(sim.observe_batch(w, sim.init_batch(w))):
            self.assertTrue((x == x[0]).all())

    def test_mixed(self):
        cases = [generate(Config(4, 28, mixed=True), i) for i in range(24)]
        self.compare([i.world for i in cases], [()] * len(cases))

    def test_gpu_replay_if_available(self):
        try:
            gpu = sim.device("gpu")
        except RuntimeError:
            self.skipTest("no GPU backend")
        with jax.default_device(gpu):
            self.test_mixed()
            self.test_examples()
