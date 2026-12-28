import unittest

import jax
import jax.numpy as j
import numpy as np

from .assay import lists
from .episodic import describe, init, load, record, rollout, training_worlds


class CheckMemory(unittest.TestCase):
    def test_history(self):
        view = load("tables")["view"][7, 0]
        st = view[j.array([[5, 6, 8], [5, 6, 8]])]
        mem = (j.zeros((2, 27, 6), int), j.zeros((2, 6), int))
        c = j.ones((2, 6), int)
        old, _, keys = describe(st, c, mem, 0)
        m = record(mem, keys[:, 0], j.array([0, 5]), j.array([1, 0]))
        ids, _, _ = describe(st, c, m, 1)
        self.assertNotEqual(ids[0, 0], old[0, 0])
        self.assertNotEqual(ids[0, 0], ids[0, 7])
        self.assertNotEqual(ids[0, 1], old[0, 1])
        self.assertEqual(ids[0, 2], old[0, 2])
        self.assertEqual(ids[0, 5], old[0, 5])
        self.assertNotEqual(ids[1, 5], old[1, 5])
        self.assertEqual(ids[1, 12], old[1, 12])
        self.assertEqual(ids[1, 0], old[1, 0])

    def test_split_and_replay(self):
        db = load("tables")
        d = training_worlds(jax.random.key(123), db)
        self.assertTrue(np.all(np.asarray((d["m"] + d["g"]) % 4) != 0))
        p = init(100)

        def run(mode):
            return np.asarray(rollout(p, db, d, jax.random.key(111), mode)[3])

        a = run("play")
        np.testing.assert_equal(a, run("play"))
        np.testing.assert_equal(a[:15], run("reset")[:15])
        b = run("assay")
        np.testing.assert_equal(
            b[:4] // 7, np.broadcast_to(np.array([0, 1, 2, 0])[:, None], b[:4].shape)
        )
        for controls in lists(np.asarray(d["c"][:, 0]), 14):
            for i, tape in enumerate(controls.T):
                self.assertTrue(np.all(np.bincount(tape % 7, minlength=6) <= d["c"][i, 0]))
