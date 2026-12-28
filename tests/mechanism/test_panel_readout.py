import unittest
from fractions import Fraction

from mechanism.panel.core import Config, generate, initialize, observe
from mechanism.panel.exact import cases
from mechanism.panel.play import play
from mechanism.panel.prior import controller
from mechanism.panel.readout import audit, replay
from mechanism.types import set_input, trigger


class Readout(unittest.TestCase):
    def test_exact_conditional_probabilities(self):
        for mode in ("none", "fixed", "greedy"):
            predicted = actual = 0
            for t in cases(True, 9):
                events = play(t, controller, mode=mode)
                r = audit(observe(t, initialize(t)), events)
                actual += events[-1].reward
                predicted += Fraction(r["chosen"], r["compatible"])
                self.assertEqual(r["chosen"], r["feasible"])
            self.assertEqual(predicted, actual)
            self.assertGreater(actual, 0)

    def test_repeated_read_and_timeout(self):
        for t in cases(True, 3):
            events = play(t, replay([trigger(2)] * 3))
            r = audit(observe(t, initialize(t)), events)
            self.assertEqual(r["reads"], 3)
            self.assertEqual(r["predictable"], 2)
            self.assertEqual(r["sensors"], 1)
            self.assertEqual(r["left"], 0)
            self.assertEqual(r["compatible"], 32)
            self.assertEqual(r["feasible"], 0)
            self.assertEqual(r["chosen"], 0)
            self.assertGreater(r["free"], 0)

    def test_dials_after_last_read(self):
        for t in cases(True, 9):
            actions = [trigger(2), set_input(0, 1), set_input(1, 1), trigger(4)]
            events = play(t, replay(actions))
            r = audit(observe(t, initialize(t)), events)
            self.assertEqual(r["left"], 8)
            self.assertEqual(r["free"], r["feasible"])
            group = [
                v
                for v in cases(True, 9)
                if play(v, replay(actions))[0].reading == events[0].reading
            ]
            self.assertEqual(
                r["chosen"], sum(v.settings[0] == v.settings[2] == 1 for v in group)
            )

    def test_requires_single_attempt(self):
        for c in (Config(resets=1), Config(labels=4, episodes=2)):
            t = generate(c, 0)
            with self.assertRaises(ValueError):
                audit(observe(t, initialize(t)), [])
