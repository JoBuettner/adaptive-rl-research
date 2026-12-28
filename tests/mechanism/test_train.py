import tempfile
import unittest

try:
    import flax  # noqa: F401
    import jax
    import numpy as np
except ImportError:
    raise unittest.SkipTest("run mechanism/setup.sh for PPO checks") from None
from mechanism.generator import Config
from mechanism.training.checkpoint import load, save
from mechanism.training.data import bank
from mechanism.training.ppo import Settings, initialize, rollout, trainer


class Training(unittest.TestCase):
    def test_resume_and_bounds(self):
        c = Config()
        cfg = Settings(width=8, batch=8, epochs=1)
        w = bank(c, 10, 8)
        state = initialize(cfg, w)
        run = trainer(cfg, c.horizon)
        key = jax.random.PRNGKey(300)
        state, key, (scores, steps, resets) = run(state, key, w, 2)
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())
        self.assertTrue((steps <= 40).all())
        self.assertFalse(resets.any())
        with tempfile.TemporaryDirectory() as folder:
            save(folder, c, cfg, state, key, 2, "iid")
            cc, args, restored, rkey, num, split = load(folder)
            self.assertEqual((cc, args, num, split), (c, cfg, 2, "iid"))
            one = run(state, key, w, 2)
            two = run(restored, rkey, w, 2)
            for x, y in zip(jax.tree.leaves(one), jax.tree.leaves(two)):
                np.testing.assert_array_equal(x, y)

    def test_padding_and_feedforward(self):
        c = Config()
        cfg = Settings(agent="mlp", width=8)
        w = bank(c, 0, 16)
        state = initialize(cfg, w)
        a = rollout(state, w, jax.random.key(50), 8, cfg.width)
        b = rollout(state, w, jax.random.key(50), 8, cfg.width, memory="erase")
        np.testing.assert_array_equal(a.action, b.action)
        self.assertFalse(a.valid[5:].any())
        self.assertTrue((a.reward.sum(0) <= 1).all())
        self.assertTrue(np.isfinite(a.logp).all())

    def test_entity_size_change(self):
        cfg = Settings(agent="entity", width=8)
        state = initialize(cfg, bank(Config(), 2, 1))
        w = bank(Config(3, 10, mixed=True), 5, 4)
        t = rollout(state, w, jax.random.key(50), 10, cfg.width, entity=True)
        self.assertEqual(t.action.shape, (10, 4))
        self.assertEqual(t.mask.shape, (10, 4, 46))
        self.assertTrue(np.isfinite(t.logp).all())
