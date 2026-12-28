import unittest
from random import Random

try:
    import flax  # noqa:F401
    import jax
    import numpy as np
except ImportError:
    raise unittest.SkipTest("run mechanism/setup.sh for the device path") from None

from mechanism.panel import core, device
from mechanism.panel.exact import cases
from mechanism.training.ppo import Settings, initialize, rollout, trainer


class DevicePanel(unittest.TestCase):
    def compare(self, name):
        rng = Random(72)
        with jax.default_device(jax.devices(name)[0]):
            c = core.Config(7, 8, 4, 1, True, 3)
            trials = [core.generate(c, i) for i in range(24)]
            t = device.pack(trials)
            states = list(map(core.initialize, trials))
            s = device.init_batch(t)
            public = jax.jit(device.observe_batch)
            advance = jax.jit(device.step_batch)
            for _ in range(c.horizon * c.episodes + 2):
                observations = jax.device_get(public(t, s))
                actions = []
                expected = []
                for i, (trial, state) in enumerate(zip(trials, states)):
                    ref = core.observe(trial, state)
                    np.testing.assert_array_equal(observations.edges[i], ref.edges)
                    np.testing.assert_array_equal(observations.order[i], ref.order)
                    np.testing.assert_array_equal(
                        observations.machine.mask[i], ref.machine.mask
                    )
                    for key in (
                        "episode",
                        "episodes",
                        "last_action",
                        "last_reward",
                        "last_reading",
                        "done",
                    ):
                        self.assertEqual(
                            getattr(observations, key)[i], getattr(ref, key)
                        )
                    for key in (
                        "bits",
                        "damaged",
                        "steps",
                        "resets",
                        "previous",
                        "terminal",
                    ):
                        np.testing.assert_array_equal(
                            getattr(observations.machine.state, key)[i],
                            getattr(ref.machine.state, key),
                        )
                    if state.done:
                        actions.append(0)
                        expected.append((0, False, True))
                        continue
                    a = rng.choice([a for a, ok in enumerate(ref.machine.mask) if ok])
                    actions.append(a)
                    states[i], r, end, done = core.step(trial, state, a)
                    expected.append((r, end, done))
                s, r, end, done = advance(t, s, np.asarray(actions, np.int32))
                np.testing.assert_array_equal(np.stack((r, end, done), 1), expected)
            self.assertTrue(all(x.done for x in states))

    def test_cpu(self):
        self.compare("cpu")

    def test_gpu(self):
        if not any(d.platform == "gpu" for d in jax.devices()):
            self.skipTest("no GPU")
        self.compare("gpu")

    def test_features_and_padding(self):
        w = device.pack(list(cases(True)))
        s = device.init_batch(w)
        o = device.observe_batch(w, s)
        features, mask, forget = device.inputs(o, "carry")
        self.assertFalse(forget.any())
        for data in (features, mask):
            self.assertTrue((data == data[0]).all())
        # Illegal operation on a gate cannot advance a lane.
        new, reward, end, done = device.step_batch(w, s, np.full(64, 6, np.int32))
        for x, y in zip(jax.tree.leaves(new), jax.tree.leaves(s)):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(reward.any() or end.any() or done.any())

    def test_training(self):
        c = core.Config(labels=4, episodes=2, horizon=4)
        w = device.pack([core.generate(c, i) for i in range(8)])
        cfg = Settings(width=8, batch=8, epochs=1)
        state = initialize(cfg, w, protocol=device)
        run = trainer(cfg, 8, protocol=device)
        state, key, (scores, steps, resets) = run(state, jax.random.PRNGKey(0), w, 2)
        self.assertTrue(((scores >= 0) & (scores <= 2)).all())
        self.assertTrue((steps <= 64).all())
        self.assertFalse(resets.any())
        for memory in ("carry", "erase", "episode", "reset"):
            rec = rollout(state, w, key, 8, cfg.width, memory=memory, protocol=device)
            self.assertTrue(np.isfinite(rec.logp).all())
            self.assertTrue((rec.reward.sum(0) <= 2).all())

    def test_transfer_layouts(self):
        from mechanism.panel.orders import evaluate
        from mechanism.panel.transfer import encode, relabel, trials

        path = trials("anchor")
        self.assertEqual(len(path), 576)
        self.assertEqual(len(trials("clean")), 96)
        t = path[0]
        self.assertEqual(relabel(relabel(t)), t)
        self.assertEqual(relabel(t).worlds, t.worlds)
        self.assertNotEqual(t.edges, relabel(t).edges)
        self.assertEqual(encode(np.asarray([[0, 1], [1, 1], [1, 0]])), ["0x6", "0x3"])
        for task in ("clean", "anchor", "tree", "large"):
            from mechanism.panel.transfer import TASKS

            c = TASKS[task]
            for t in trials(task)[:3]:
                for policy in (
                    "fixed",
                    "skip",
                    "greedy",
                    "fresh",
                    "local",
                    "none",
                    "witness",
                ):
                    scores, steps, tests = evaluate(t, c, policy, 0)
                    self.assertEqual(len(scores), c.episodes)
                    self.assertLessEqual(steps, c.horizon * c.episodes)
                    self.assertGreaterEqual(steps, tests + c.episodes)

    def test_history_intervention(self):
        from mechanism.panel.history import available, labels, variants

        t, new, other, shared = list(variants("clean"))[:4]
        self.assertEqual(len(set(labels(t))), 3)
        for v in (new, other, shared):
            self.assertEqual(t.worlds[1:], v.worlds[1:])
            self.assertNotEqual(t.worlds[0], v.worlds[0])
            self.assertEqual(t.orders, v.orders)
        self.assertEqual(new.worlds[0].rules[-1], other.worlds[0].rules[-1])
        self.assertNotEqual(new.worlds[0].rules[-1], shared.worlds[0].rules[-1])
        self.assertEqual(available([0, 1, 0, 1], ["a", "b", "a", "a"]), 0.75)


class TrainingSampler(unittest.TestCase):
    def test_draws_are_valid_worlds(self):
        from functools import partial

        for c in (
            core.Config(4, 6, 3),
            core.Config(6, 9, 4, 1, True, 1),
            core.Config(8, 12, 6, mixed=True, anchors=1),
            core.Config(6, 15, mixed=True, anchors=2, topology="path"),
        ):
            t = core.generate(c, 26)
            pool = device.pack([t] * 64)
            sample = jax.jit(partial(device.redraw, c))
            key = jax.random.PRNGKey(71)
            batch = sample(key, pool)
            same = sample(key, pool)
            for x, y in zip(jax.tree.leaves(batch), jax.tree.leaves(same)):
                np.testing.assert_array_equal(x, y)
            other = sample(jax.random.PRNGKey(72), pool)
            self.assertFalse(
                np.array_equal(batch.machines.required, other.machines.required)
            )
            worlds = []
            for required, ops in zip(
                np.asarray(batch.machines.required), np.asarray(batch.machines.ops)
            ):
                bits = [-1] * c.labels
                for j, edge in enumerate(t.edges):
                    for axis, i in enumerate(edge):
                        bits[i] = int(required[0, j + 2, axis])
                row = ops[0, 2:-1].tolist()
                self.assertGreater(sum(op != 2 for op in row), 0)
                if c.anchors is not None:
                    self.assertEqual(sum(op != 2 for op in row), c.anchors)
                if not c.mixed:
                    self.assertEqual(set(row), {0})
                worlds.append(core.build(c, t.edges, t.orders, bits, row))
            self.assertGreater(len({t.settings for t in worlds}), 8)
            ref = device.pack(worlds)
            for x, y in zip(jax.tree.leaves(batch), jax.tree.leaves(ref)):
                np.testing.assert_array_equal(x, y)
            # Hidden redraw must leave the entire initial public batch unchanged.
            before = device.observe_batch(pool, device.init_batch(pool))
            after = device.observe_batch(batch, device.init_batch(batch))
            for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(after)):
                np.testing.assert_array_equal(x, y)

    def test_familiar_public_layout(self):
        from mechanism.panel.banks import variants

        v = variants("tree")
        for t, f, r in zip(v["train"], v["flipped"], v["new_rules"]):
            self.assertEqual(t.edges, f.edges)
            self.assertEqual(t.orders, f.orders)
            self.assertEqual(t.edges, r.edges)
            self.assertEqual(t.orders, r.orders)
            self.assertEqual(t.settings, tuple(1 - x for x in f.settings))
            self.assertEqual(
                [rule.op for rule in t.worlds[0].rules],
                [rule.op for rule in f.worlds[0].rules],
            )

    def test_instrument_swap(self):
        from mechanism.panel.banks import instruments

        data = instruments("tree")
        changed = 0
        for t, u, f in zip(
            data["eval"], data["unrelated"], data["first_only"], strict=True
        ):
            self.assertEqual(t.orders, u.orders)
            self.assertEqual(t.edges, u.edges)
            self.assertEqual(t.witnesses, u.witnesses)
            self.assertEqual((u.worlds[0], *t.worlds[1:]), f.worlds)
            for x, y in zip(t.worlds, u.worlds, strict=True):
                changed += x.rules[:-1] != y.rules[:-1]
                self.assertEqual(x.rules[-1], y.rules[-1])
                self.assertEqual(y.rules[:-1], u.worlds[0].rules[:-1])
        self.assertGreater(changed, 0)
