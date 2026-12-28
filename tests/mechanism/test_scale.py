import json
import shutil
import tempfile
import unittest
from pathlib import Path

from mechanism.agents.mixed import PRIOR, design, fixed_order
from mechanism.generator import Config, generate
from mechanism.study import play


class Mixed(unittest.TestCase):
    def test_exact_costs(self):
        for name, script in [("mixed_fixed", fixed_order()), ("mixed_adaptive", None)]:
            # One representative of every (u,v,operator) triple.
            by_rule = {}
            for seed in range(128):
                case = generate(Config(1, 11, mixed=True), seed)
                _, code, _, op = case.signature[0]
                win, steps, *_ = play(case.world, name)
                self.assertEqual(win, 1)
                by_rule[code, op] = steps
            self.assertEqual(len(by_rule), 12)
            expected = 24 + sum(design(u, PRIOR, (0, 0), script)[0] for u in (0, 1))
            self.assertEqual(sum(by_rule.values()), expected)

    def test_linked(self):
        for seed in range(16):
            case = generate(Config(8, 88, mixed=True), seed)
            self.assertTrue(play(case.world, "mixed_adaptive")[0])
            self.assertTrue(play(case.world, "mixed_fixed")[0])
            self.assertEqual(sorted(row[2] for row in case.signature), list(range(8)))

    def test_recorded_scale(self):
        try:
            from mechanism.evaluation.scale import summarize
        except ModuleNotFoundError as e:
            if e.name not in ("jax", "flax", "numpy", "optax"):
                raise
            self.skipTest("run mechanism/setup.sh")
        folder = Path(__file__).resolve().parents[2] / "results/mechanism"
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copyfile(folder / "scale.csv", Path(tmp) / "scale.csv")
            summarize(Path(tmp))
            rows = json.loads((Path(tmp) / "scale.json").read_text())
            self.assertEqual(rows, json.loads((folder / "scale.json").read_text()))
            self.assertEqual(len(rows), 20)
            self.assertTrue(
                all(r["wins"]["oracle"] == r["worlds"] == 128 for r in rows)
            )
