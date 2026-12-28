import csv
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("run mechanism/setup.sh for the census") from None

from mechanism.panel.exact import Census, cases
from mechanism.panel.play import play
from mechanism.reference.exact import solve


class PanelCensus(unittest.TestCase):
    def test_primitives(self):
        for mixed in (False, True):
            c = Census(mixed)
            for h in (3, 4):
                result = solve([t.worlds[0] for t in cases(mixed, h)])
                self.assertEqual(result["adaptive"], c.value(c.all, 0)[h])
                self.assertEqual(result["blind"], c.stop(c.all, 0)[h])
                self.assertEqual(result["fixed"], result["adaptive"])
                self.assertEqual(
                    [int(v[h]) for v in c.first()], list(result["first"].values())
                )

    def test_recorded_plans(self):
        path = Path(__file__).resolve().parents[2] / "results/adaptation/panel/tiny.csv"
        with path.open() as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data), 30)
        for mixed in (False, True):
            c = Census(mixed)
            free = c.value(c.all, 0)
            np.testing.assert_array_equal(free, np.maximum.reduce(c.first()))
            for row in data:
                if int(row["mixed"]) != mixed:
                    continue
                h = int(row["budget"])
                worlds = list(cases(mixed, h))
                self.assertEqual(len(worlds), int(row["draws"]))
                for name, args in [
                    ("fixed", {"script": tuple(map(int, row["script"]))}),
                    ("sensor_order", {"sensors": tuple(map(int, row["sensors"]))}),
                    ("adaptive", {}),
                ]:
                    wins = sum(play(t, c.policy, **args)[-1].reward for t in worlds)
                    self.assertEqual(wins, int(row[name]), (mixed, h, name))

    def test_choice_and_link(self):
        import tempfile

        from mechanism.panel.evidence import study

        folder = Path(__file__).resolve().parents[2] / "results/adaptation/panel"
        with tempfile.TemporaryDirectory() as tmp:
            study(Path(tmp))
            for name in ("choice.csv", "link.csv"):
                self.assertEqual(
                    (Path(tmp) / name).read_bytes(), (folder / name).read_bytes()
                )
        c = Census(True)
        after_zero = c.first(c.all ^ c.yes[0])
        self.assertEqual(
            [int(after_zero[5][i] - after_zero[1][i]) for i in (2, 4)], [-6, 2]
        )
