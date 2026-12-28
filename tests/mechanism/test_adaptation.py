import json
import unittest
from pathlib import Path

try:
    from mechanism.evaluate import census
    from mechanism.evaluation.analyze import analyze
except ImportError as e:
    if e.name not in ("jax", "flax", "optax", "numpy"):
        raise
    raise unittest.SkipTest("use setup.sh for the learning study") from e
from mechanism.generator import Config, generate
from mechanism.reference.simulator import initialize, observe
from mechanism.training.data import canonical


class Adaptation(unittest.TestCase):
    def test_exact_parity_partition(self):
        c = Config(2, 10)
        train = {generate(c, i, "even").signature for i in range(10000, 10512)}
        seen = {i.signature for i in census(c, "even")}
        unseen = {i.signature for i in census(c, "odd")}
        self.assertEqual(train, seen)
        self.assertEqual((len(seen), len(unseen)), (8, 8))
        self.assertFalse(seen.intersection(unseen))
        for group in (seen, unseen):
            for j in range(2):
                self.assertEqual({s[j][1] for s in group}, set(range(4)))

    def test_role_permutation(self):
        c = Config(2, 10)
        cases = [canonical(generate(c, i, codes=[0, 3]).world) for i in range(16)]
        self.assertEqual(len(set(cases)), 1)
        other = canonical(generate(c, 7, codes=[1, 1]).world)
        self.assertEqual(
            observe(cases[0], initialize(cases[0])), observe(other, initialize(other))
        )

    def test_replay(self):
        folder = Path(__file__).resolve().parents[2] / "results/mechanism"
        summary = analyze(folder)
        self.assertEqual(summary, json.loads((folder / "adaptation.json").read_text()))
        self.assertEqual(len(summary), 5)
        for group in summary.values():
            self.assertEqual(len(group["base_carry"]["runs"]), 5)
