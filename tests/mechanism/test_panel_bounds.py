import unittest
from collections import Counter, defaultdict
from itertools import pairwise, product

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("run mechanism/setup.sh for the finite prior") from None

from mechanism.panel.bounds import best_counts, observations, path, run
from mechanism.panel.continuation import continuation
from mechanism.panel.core import Config, build, generate
from mechanism.panel.exact import Census
from mechanism.panel.play import play
from mechanism.panel.prior import Prior, assignments, controller


class Bound(unittest.TestCase):
    def test_subsets(self):
        prior = Prior(path((1, 0, 1)), anchors=1)
        targets = prior.targets((0, 3))
        rows = observations(prior, targets)
        sets = np.asarray([0, 8, 11, 101, 411, 2222, 4095], np.uint32)
        direct = []
        for mask in sets:
            freq = defaultdict(Counter)
            for x in rows.tolist():
                freq[(x >> 2) & int(mask)][x % 4] += 1
            direct.append(sum(max(v.values()) for v in freq.values()))
        np.testing.assert_array_equal(best_counts(rows, sets), direct)
        with self.assertRaises(ValueError):
            Prior(path((0,) * 11))

    def test_primitive_replay(self):
        edges = path((0, 1, 1))
        for h, n, upper, *scores in run(edges):
            if h not in (7, 11, 13, 16):
                continue
            c = Config(4, h, mixed=True, anchors=1)
            trials = [
                build(c, edges, ((0, 3),), bits, types)
                for bits in product(range(2), repeat=4)
                for types in assignments(3, True, 1)
            ]
            self.assertEqual(len(trials), n)
            for name, total in zip(("fixed", "skip", "greedy"), scores):
                actual = sum(
                    play(t, controller, mode=name, anchors=1)[-1].reward for t in trials
                )
                self.assertEqual(actual, total)
            self.assertLessEqual(scores[0], upper)
            script = tuple(map(int, scores[-1].split()))
            optimal = sum(
                play(t, controller, mode="fixed", anchors=1, order=script)[-1].reward
                for t in trials
            )
            self.assertEqual(optimal, scores[-2])

    def test_continuation(self):
        # Independent three-label solver, restricted to exactly one absolute gate.
        c = Census(True)
        roots = 0
        for i, ops in enumerate(product(range(3), repeat=2)):
            if ops.count(2) == 1:
                roots |= sum(1 << (8 * bits + i) for bits in range(8))
        total = 0
        for a, b in product(range(2), repeat=2):
            subset = roots
            for q, v in ((0, a), (4, b)):
                subset &= c.yes[q] if v else ~c.yes[q]
            total += c.value(subset, 0)
        actual, _ = continuation(path((0, 0)))
        np.testing.assert_array_equal(actual[2:], total[: len(actual) - 2])

    def test_new_goals(self):
        for mixed, anchors in ((False, None), (True, 1), (True, None)):
            for seed in range(8):
                t = generate(Config(5, 24, 4, mixed=mixed, anchors=anchors), seed)
                for mode in ("fixed", "skip"):
                    events = play(
                        t, controller, mode=mode, mixed=mixed, anchors=anchors
                    )
                    self.assertEqual(sum(e.reward for e in events), 4)

    def test_sweep_replay(self):
        from mechanism.panel.continuation import controller as optimal_suffix

        edges = path((0, 1, 1))
        c = Config(4, 14, mixed=True, anchors=1)
        trials = [
            build(c, edges, ((0, 3),), bits, types)
            for bits in product(range(2), repeat=4)
            for types in assignments(3, True, 1)
        ]
        total = sum(play(t, optimal_suffix)[-1].reward for t in trials)
        self.assertEqual(total, continuation(edges)[0][14])

    def test_exact_fixed_enumeration(self):
        import csv
        from pathlib import Path

        from mechanism.panel.bounds import fixed_values

        path = Path(__file__).resolve().parents[2] / "results/adaptation/panel/tiny.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for mixed in (False, True):
            prior = Prior(((0, 1), (1, 2)), mixed)
            _, actual, _ = fixed_values(prior, prior.targets((0, 2)))
            expected = [int(r["fixed"]) for r in rows if int(r["mixed"]) == mixed]
            np.testing.assert_array_equal(actual[3:], expected[: len(actual) - 3])


class TwoStage(unittest.TestCase):
    def test_optimal_second_list(self):
        from itertools import permutations

        from mechanism.panel.prior import winning
        from mechanism.panel.twostage import groups, study

        edges = path((0, 1))
        p = Prior(edges, anchors=1)
        targets = p.targets((0, 2))
        remaining = (1, 2, 3, 5, 6, 7)
        curves = study(edges)
        for h in (6, 8, 10, 12):
            for (code, b), (j, draws, wins, script) in zip(
                groups(p), curves[h], strict=True
            ):
                self.assertEqual((code, b.bit_count()), (j, draws))
                self.assertTrue(set(script).issubset(remaining))
                direct = max(
                    winning(p, targets, plan, "fixed", h - 2, b).bit_count()
                    for plan in permutations(remaining)
                )
                self.assertEqual(wins, direct)

    def test_gate_counts(self):
        from mechanism.panel.continuation import controller as adaptive
        from mechanism.panel.continuation import planner
        from mechanism.panel.twostage import policy, study

        edges = path((1, 0, 0))
        h = 12
        for k in (2, 3, None):
            c = Config(4, h, mixed=True, anchors=k)
            prior = Prior(edges, anchors=k)
            targets = prior.targets((0, 3))
            best = planner(prior, targets, h)
            lists = study(edges, k)[h]
            scripts = {r[0]: r[3] for r in lists}
            fixed = free = 0
            for bits in product(range(2), repeat=4):
                for ops in assignments(3, True, k):
                    t = build(c, edges, ((0, 3),), bits, ops)
                    fixed += play(t, policy, scripts=scripts, anchors=k)[-1].reward
                    free += play(t, adaptive, cached=best, anchors=k)[-1].reward
            self.assertEqual(fixed, sum(r[2] for r in lists))
            self.assertEqual(free, continuation(edges, k)[0][h])
            self.assertLessEqual(fixed, free)

    def test_six_label_audit_on_small_instance(self):
        from mechanism.panel.depth import compare
        from mechanism.panel.frontier import replay

        stem = "101"
        c = Config(4, 10, mixed=True, anchors=2, topology="path")
        edges = path(map(int, stem))
        fixed = next(row for row in run(edges, 2) if row[0] == c.horizon)
        script = tuple(map(int, fixed[-1].split()))
        expected = next(
            row
            for row in compare(tuple(map(int, stem)), 2)[0]
            if row["budget"] == c.horizon
        )
        result = replay(c, stem, script)
        self.assertEqual(
            [r["wins"] for r in result],
            [fixed[-2], expected["two_stage"], expected["adaptive"]],
        )


class MissingInstrument(unittest.TestCase):
    def test_middle_direction_and_local_ceiling(self):
        from mechanism.panel.middle import audit

        c = Config(4, 9, mixed=True, anchors=2, topology="path")
        values, n, _, _ = audit(c, (1, 0, 1), 20)
        swapped = audit(c, (1, 1, 1), 20)
        self.assertEqual(values, swapped[0])
        self.assertEqual(values[1], n // 4)
        # AB and CD are disconnected. Both are absolute with probability
        # 1/3. Otherwise one endpoint bit remains unknowable.
        self.assertEqual(values[-1] * 3, 2 * n)
        self.assertTrue(all(x <= y for x, y in pairwise(values)))
