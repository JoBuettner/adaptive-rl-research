"""Cross-check exact bounds without importing any external research package."""
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import unittest

from probes import exact, gates
from probes.analyze import read

RESULTS = Path(__file__).resolve().parents[1] / "results/probes"


class Diagnosis(unittest.TestCase):
    def test_lock_objective_and_witness(self):
        rows = exact.locks()
        self.assertEqual([r["fixed"] for r in rows["both"]], [1, 2, 4, 5, 6])
        self.assertEqual([r["adaptive"] for r in rows["both"]], [1, 2, 4, 6, 6])
        self.assertEqual(rows["one"][2]["fixed"], 6)
        for world in exact.LOCKS:
            def ok(q):
                return exact.opens(world, q)

            if ok("AB"):
                predicted = ("A", 0) if ok("AC") else ("B", 1)
            elif ok("BA"):
                predicted = ("B", 0) if ok("BC") else ("A", 1)
            else:
                predicted = ("C", 0) if ok("CA") else ("C", 1)
            self.assertEqual(predicted, world)
            answer = "AB" if ok("AB") else "BC" if ok("BC") else "CA"
            self.assertTrue(ok(answer))

    def test_counts_against_closed_form(self):
        for n in range(3, 10):
            for k in range(4):
                counts = exact.path_counts(n, k)
                self.assertEqual(counts["fixed"], min(n, 2 * k + 1))
                self.assertEqual(counts["adaptive"], min(n, 2 ** (k + 1) - 1))

    def test_pulse_observation(self):
        for site in range(1, 8):
            for a, b in product(range(1, 8), repeat=2):
                self.assertEqual(exact.reading(a, site) == exact.reading(b, site),
                                 exact.affected(a, site, 8) == exact.affected(b, site, 8))

    def test_memory_and_order(self):
        # Exhaust *all* two-command plans, all polarities and possible roots.
        sites = range(5)
        plans = tuple(product(product(sites, (0, 1)), repeat=2))
        wins = dict.fromkeys(plans, 0)
        for dark in product((0, 1), repeat=5):
            for root in (1, 2, 3):
                successful = [a for a in plans if exact.operate(root, dark, a) == set(range(4))]
                self.assertEqual(successful, [exact.commands(root, 4, dark)])
                wins[successful[0]] += 1
        self.assertEqual(Fraction(max(wins.values()), sum(wins.values())), Fraction(1, 12))

    def test_price_horizon_and_feedback(self):
        def solve(h, price, mode="adaptive"):
            return exact.optimize(7, h, 2, price, mode)

        self.assertEqual(solve(1, 30)["first"], "write")
        self.assertEqual(solve(4, 30)["first"], "probe")
        self.assertEqual(solve(1, 6)["probes"], "13/7")
        self.assertEqual(solve(1, 6)["net"], "67/84")
        self.assertEqual(solve(1, 6, "menu")["net"], "233/420")
        # No probes, four guesses. Failures remove one candidate each time.
        self.assertEqual(Fraction(solve(4, 6, "passive")["net"]),
                         Fraction(4 + 3 + 2 + 1, 7) - Fraction(4, 60))
        self.assertEqual(solve(4, 30, "menu")["net"], "601/210")
        self.assertEqual(solve(4, 30)["net"], "631/210")

    def test_gate_certificates(self):
        self.assertTrue(set(gates.PAIRS).isdisjoint(gates.TRIPLES))
        # Direct decoding independent of the bitset implementation.
        def signature(w, inputs):
            return tuple(gates.lights(w, q) for q in inputs)

        self.assertEqual(len({signature(w, gates.TRIPLES) for w in gates.WORLDS}), 60)
        fixed = max(len({signature(w, s) for w in gates.WORLDS})
                    for s in combinations(gates.PAIRS, 8))
        self.assertEqual(fixed, 55)
        histories = set()
        for w in gates.WORLDS:
            trace = gates.trace(w, 8, True)
            histories.add(tuple((q, y) for q, y, _ in trace))
            self.assertEqual(trace[-1][2], 1)
            self.assertLessEqual(len(trace), 8)
        self.assertEqual(len(histories), 60)
        self.assertEqual(gates.best(gates.ALL, 5, False)[0], 539)
        self.assertEqual(gates.best(gates.ALL, 5, False, True)[0], 525)

    def test_exact_artifacts(self):
        for name, module in (("exact", exact), ("gates", gates)):
            expected = json.loads((RESULTS / f"{name}.json").read_text())
            self.assertEqual(json.loads(json.dumps(module.results())), expected)


class PairedEvidence(unittest.TestCase):
    def test_fixed_coverage(self):
        rows = read(RESULTS, "OpenLock")
        self.assertEqual(len({(r["scenario"], r["layout"]) for r in rows}), 22)
        for r in rows:
            self.assertEqual(r["success"], "1")
            self.assertEqual(r["opened"], r["credited"])
            self.assertEqual(len(r["opened"].split()), r["active"].count("1") - 1)

    def test_paired_worlds(self):
        rows = read(RESULTS, "causalverse")
        self.assertEqual(len(rows), 96 * 7)
        for i in range(1100, 1196):
            arms = {r["policy"]: r for r in rows if int(r["index"]) == i}
            self.assertEqual(len(arms), 7)
            self.assertEqual(len({(a["edges"], a["shd0"]) for a in arms.values()}), 1)
            self.assertEqual(arms["eig"]["plan"].split()[0],
                             arms["first_cycle"]["plan"].split()[0])
        rows = read(RESULTS, "boxing-gym")
        self.assertEqual(len(rows), 256 * 4)
        for i in range(2000, 2256):
            arms = {r["policy"]: r for r in rows if int(r["seed"]) == i}
            self.assertEqual(len(arms), 4)
            self.assertEqual(len({a["max_truth"] for a in arms.values()}), 1)

    def test_response_replays_original_first_two_actions(self):
        plans = {(r["index"], r["policy"]): r["plan"].split()
                 for r in read(RESULTS, "causalverse")}
        rows = read(RESULTS, "response")
        self.assertEqual(len({(r["index"], r["policy"]) for r in rows}), 192)
        for r in rows:
            self.assertEqual(plans[r["index"], r["policy"]][:2],
                             [r["first"], r["original"]])
            if r["policy"] == "round_robin":
                self.assertEqual(r["original"], r["alternate"])
        self.assertEqual(sum(r["original"] != r["alternate"] for r in rows), 56)
