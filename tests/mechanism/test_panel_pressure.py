import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("run mechanism/setup.sh for the census") from None

from mechanism.panel import pressure as p
from mechanism.panel.core import initialize, observe, step
from mechanism.panel.play import play
from mechanism.panel.readout import replay


def idle(o):
    while True:
        yield p.ACTIONS[0]


class Pressure(unittest.TestCase):
    def test_deadlines_and_regret(self):
        rows = list(p.summarize(p.evaluate("tiny", {"idle": idle})))
        self.assertEqual(len(rows), 16)
        for h, fixed, best in zip(
            p.BUDGETS["tiny"], (30, 33, 45, 64), (30, 37, 53, 64)
        ):
            methods = {r["policy"]: r for r in rows if r["budget"] == h}
            self.assertEqual(methods["idle"]["win"], 0)
            self.assertEqual(methods["fixed"]["win"], fixed / 64)
            self.assertEqual(methods["fixed"]["branching"], 0)
            self.assertEqual(methods["optimal"]["win"], best / 64)
            self.assertEqual(methods["fixed"]["selection_gain"], 0)
            if h == 9:
                self.assertEqual(methods["optimal"]["selection_gain"], 8 / 64)
            for row in methods.values():
                self.assertLessEqual(row["best_used_list"], fixed / 64)
                self.assertLessEqual(row["win"], row["tree"])
                self.assertLessEqual(row["tree"], best / 64)
                self.assertAlmostEqual(row["win"], row["chosen"])
                self.assertAlmostEqual(
                    sum(row[k] for k in p.LOSSES), best / 64 - row["win"]
                )

    def test_no_private_tree(self):
        c = p.Census(True)
        rows = [{"draw": i, "actions": "8 14" if i else "11 14"} for i in range(64)]
        with self.assertRaisesRegex(ValueError, "deterministic"):
            p.selection(c, rows, 5)

    def test_path_pairing(self):
        def private(t):
            return t.edges, t.settings, t.worlds[0].rules

        small, large = (
            list(map(private, p.worlds("path", h, 99, 8))) for h in (10, 24)
        )
        self.assertEqual(small, large)
        rows = list(p.summarize(p.evaluate("path", start=99, samples=8)))
        self.assertEqual(len(rows), 6)
        self.assertEqual(
            next(
                r["win"] for r in rows if r["policy"] == "fixed" and r["budget"] == 24
            ),
            1,
        )
        self.assertNotIn("missed", rows[0])

    def test_deadline_reversal(self):
        c = p.Census(True)
        dark = c.all ^ c.yes[0]
        for b in (c.all, dark, c.yes[0], dark & c.yes[6]):
            for xy in range(4):
                for left in range(1, 15):
                    values = p.decision(c, b, xy, left)
                    self.assertEqual(max(values.values()), c.value(b, xy)[left])
                    self.assertEqual(values[14], (b & c.answers[xy]).bit_count())
        for b, left, expected in (
            (dark, 6, (18, 17)),
            (c.yes[0], 6, (16, 19)),
            (c.yes[0], 8, (27, 23)),
        ):
            q = p.decision(c, b, 0, left)
            self.assertEqual((q[11], q[1]), expected)
        self.assertEqual(p.memory_reference(c, 9), (178 / 256, 148 / 256))
        with self.assertRaises(ValueError):
            p.decision(c, 0, 0, 2)
        with self.assertRaises(ValueError):
            p.decision(c, c.all, 4, 2)

    def test_stopping_is_not_branching(self):
        rows = [{"actions": s} for s in ("14", "8 14", "8 1 11 14")]
        self.assertEqual(p.branching(rows), 0)
        self.assertEqual(p.branching(rows + [{"actions": "8 4 11 14"}]), 0.25)
        self.assertEqual(p.branching(rows + [{"actions": "8 1 8 14"}]), 0.25)


try:
    import flax
except ImportError:
    flax = None


@unittest.skipIf(flax is None, "run mechanism/setup.sh for checkpoint checks")
class Checkpoints(unittest.TestCase):
    def test_training_bank(self):
        from mechanism.panel.run import Config, sample, training_bank

        c = Config(canonical=True, mixed=True)
        self.assertEqual(
            training_bank(c, "iid", None), (sample(c, "iid", 80000, 512), 8)
        )
        bank, limit = training_bank(c, "iid", [9, 5])
        self.assertEqual(limit, 9)
        self.assertEqual(bank, p.worlds("tiny", 9) + p.worlds("tiny", 5))
        for bad in ([], [2, 10], [5, 5]):
            with self.assertRaises(ValueError):
                training_bank(c, "iid", bad)

    def test_equal_display_opposite_old_result(self):
        from mechanism.panel.policy_checks import decode_bit, pairs

        trials, prefix, donor, labels, budgets, unique, weight = pairs()
        obs = []
        for i, t in enumerate(trials):
            s = initialize(t)
            for a in prefix[:, i]:
                s = step(t, s, int(a))[0]
            obs.append(observe(t, s))
        self.assertEqual(len(unique), 64)
        self.assertEqual(obs, [obs[j] for j in donor])
        np.testing.assert_array_equal(prefix, prefix[:, donor])
        np.testing.assert_array_equal(labels, 1 - labels[donor])
        self.assertTrue(((0 < weight) & (weight < 1)).all())
        np.testing.assert_allclose(weight + weight[donor], 1)
        for i in unique:
            same = np.array([o == obs[i] for o in obs]) & (
                prefix == prefix[:, i, None]
            ).all(axis=0)
            self.assertAlmostEqual(weight[i], np.mean(labels[same] != labels[i]))
        x, y = budgets[unique], labels[unique]
        self.assertEqual(decode_bit(y[:, None], y, x, 9), 1)
        self.assertEqual(decode_bit(np.zeros((len(y), 2)), y, x, 9), 0.5)

    def test_forced_replay(self):
        from mechanism.panel import device
        from mechanism.panel.policy_checks import Frozen, pairs
        from mechanism.training.ppo import Settings
        from mechanism.training.ppo import initialize as init_policy

        trials, prefix, donor, *_rest = pairs()
        trials, prefix, donor = trials[:64], prefix[:, :64], donor[:64]
        bank = device.pack(trials)
        params = init_policy(Settings(width=8), bank, protocol=device).params
        m = Frozen(params, "gru", 8, "iid")
        original = m.run(bank, 5, prefix)
        swapped = m.run(bank, 5, prefix, donor)
        np.testing.assert_allclose(swapped.memory, original.memory[donor])
        np.testing.assert_allclose(
            swapped.probabilities, original.probabilities[donor], atol=1e-6
        )
        for actions, lengths, scores, *_ in (original, swapped):
            np.testing.assert_array_equal(actions[:, :3], prefix.T)
            for t, seq, n, score in zip(trials, actions, lengths, scores, strict=True):
                events = play(t, replay(seq[:n].tolist()))
                self.assertEqual((len(events), events[-1].reward), (n, score))
