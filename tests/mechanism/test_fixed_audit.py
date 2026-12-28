import shutil
import subprocess
import tempfile
import unittest
from itertools import product
from math import comb
from pathlib import Path

try:
    from mechanism.panel.bounds import fixed_values, path, tours
    from mechanism.panel.fixed_audit import exhaustive
    from mechanism.panel.prior import Prior
except ModuleNotFoundError as e:
    if e.name != "numpy":
        raise
    raise unittest.SkipTest("run mechanism/setup.sh for the census") from None


def count(sensors, h):
    """Count affordable subsets grouped by number of readings at each dial setting."""
    total = 0
    for counts in product(range(sensors + 1), repeat=4):
        if sum(counts) > h - 2:
            continue
        movement = tours(tuple(i for i, n in enumerate(counts) if n))[0]
        if sum(counts) + movement <= h - 2:
            ways = 1
            for n in counts:
                ways *= comb(sensors, n)
            total += ways
    return total


@unittest.skipUnless(shutil.which("g++"), "optional fixed audit uses a C++17 compiler")
class FixedAudit(unittest.TestCase):
    def test_equivalence(self):
        src = Path(__file__).resolve().parents[2] / "mechanism/panel/subsets.cpp"
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "subsets"
            subprocess.run(
                ["g++", "-std=c++17", "-O3", str(src), "-o", str(exe)], check=True
            )
            for edges, k in [
                (path((0, 0)), None),
                (path((1, 0, 1)), 1),
                (((0, 2), (3, 2), (2, 1)), 2),
                (path((1, 1, 0, 1)), 1),
            ]:
                prior = Prior(edges, anchors=k)
                target = prior.targets((0, len(edges)))
                _, exact, _ = fixed_values(prior, target)
                for h in range(3, 13):
                    mask, plan, n = exhaustive(exe, prior, target, h)
                    self.assertEqual(mask.bit_count(), exact[h])
                    self.assertEqual(n, count(len(edges), h))
                    self.assertEqual(len(plan), len(set(plan)))
            self.assertEqual(count(7, 12), 2091199)


class Suffix(unittest.TestCase):
    def test_public_replay(self):
        from mechanism.panel.continuation import continuation as path_value
        from mechanism.panel.core import Config, build
        from mechanism.panel.fixed_audit import continuation, prefix
        from mechanism.panel.play import play
        from mechanism.panel.prior import assignments

        c = Config(4, 9, mixed=True, anchors=1)
        edges = path((1, 0, 0))
        targets = ((0, 3),)
        p = Prior(edges, anchors=1)
        hit, policy = continuation(p, p.targets(targets[0]), (0, 4, 8), 9)
        self.assertEqual(hit.bit_count(), path_value(edges)[0][9])
        score = 0
        for gates in assignments(3, True, 1):
            for i in range(16):
                bits = tuple((i >> j) & 1 for j in range(4))
                t = build(c, edges, targets, bits, gates)
                trace = play(t, policy)
                self.assertEqual([e.action for e in trace[:3]], [8, 11, 14])
                self.assertEqual(trace[-1].reward, (hit >> score) & 1)
                score += 1
        self.assertEqual(score, 96)
        self.assertEqual(prefix((0, 4, 8, 3, 5)), (0, 4, 8, 3))
