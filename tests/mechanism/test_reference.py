import unittest
from dataclasses import replace

from mechanism.examples import EXAMPLES, REPLAYS, order, recovery
from mechanism.reference.simulator import initialize, observe, step


class Reference(unittest.TestCase):
    def test_examples(self):
        for name, make in EXAMPLES.items():
            w = make()
            s = initialize(w)
            reward_sum = 0
            for a in REPLAYS[name]:
                self.assertTrue(observe(w, s).mask[a])
                s, reward, done, timeout = step(w, s, a)
                reward_sum += reward
                self.assertFalse(timeout)
            self.assertTrue(done)
            self.assertEqual(reward_sum, 1)
            self.assertFalse(any(observe(w, s).mask))
            with self.assertRaises(ValueError):
                step(w, s, 0)

    def test_irreversibility_reset(self):
        w = recovery()
        s = step(w, initialize(w), 17)[0]
        self.assertTrue(s.damaged[5])
        self.assertEqual(step(w, s, 17)[0].damaged, s.damaged)
        s = step(w, s, 18)[0]
        self.assertTrue(observe(w, s).was_reset)
        self.assertEqual(s.bits, initialize(w).bits)
        self.assertFalse(any(s.damaged))
        self.assertEqual((s.steps, s.resets), (6, 0))
        for a in [-1, 2, 6, 18, 19]:
            with self.assertRaises(ValueError):
                step(w, s, a)

    def test_timeout_and_public_interface(self):
        w = replace(order(), horizon=1)
        s = initialize(w)
        self.assertTrue(step(w, s, 0)[3])
        self.assertEqual(
            observe(w, s),
            observe(
                replace(
                    w,
                    rules=tuple(
                        replace(r, required=tuple(1 - v for v in r.required))
                        for r in w.rules
                    ),
                ),
                s,
            ),
        )
        self.assertFalse(any(observe(w, s, wiring=False).ports))
