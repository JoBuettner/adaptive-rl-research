"""Summarize M4 finite supports. Uncertainty here is across training seeds."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def effect(values):
    if len(values) != 16:
        raise ValueError("expected 16 independent fits")
    half = 2.131 * stdev(values) / 4
    return [mean(values), mean(values) - half, mean(values) + half]


def fraction(r, k, parity=None):
    n = r["cases"]
    wins = int(r[k], 16)
    if not 0 <= wins < 1 << n:
        raise ValueError("mask outside census")
    return mean(
        (wins >> i) & 1
        for i in range(n)
        if parity is None or (i // (n // 8)).bit_count() % 2 == parity
    )


def analyze(root):
    with (root / "curve.csv").open() as f:
        curve = list(csv.DictReader(f))
    assert len(curve) == 128 * 8
    groups = defaultdict(list)
    by_fit = defaultdict(dict)
    with (root / "rows.csv").open() as f:
        for record in csv.DictReader(f):
            key = (record.pop("arm"), record.pop("agent"))
            r = {k: v if k in ("wins", "erased") else int(v) for k, v in record.items()}
            groups[(*key, r["budget"])].append(r)
            assert r["budget"] not in by_fit[(*key, r["seed"])]
            by_fit[(*key, r["seed"])][r["budget"]] = r
    assert len(groups) == 26 and len(by_fit) == 128
    outputs = {}
    for (arm, agent, h), rows in groups.items():
        assert sorted(r["seed"] for r in rows) == list(range(101, 117))
        wins = [fraction(r, "wins") for r in rows]
        erase = [fraction(r, "erased") for r in rows]
        gap = [fraction(r, "wins", 0) - fraction(r, "wins", 1) for r in rows]
        outputs[f"{arm}_{agent}_{h}"] = {
            "wins": effect(wins),
            "erase": effect(erase),
            "memory_gap": effect([x - y for x, y in zip(wins, erase)]),
            "even": mean(fraction(r, "wins", 0) for r in rows),
            "odd": mean(fraction(r, "wins", 1) for r in rows),
            "parity_gap": effect(gap),
            "first_AB": sum(r["first"] == 8 for r in rows),
            "first_read": sum(r["first"] in (8, 11) for r in rows),
            "changed": sum(r["after_dark"] != r["after_light"] for r in rows),
            "probes": mean(r["probes"] / r["cases"] for r in rows),
            "above_fixed": sum(w > (7 / 8 if h == 8 else 45 / 64) for w in wins)
            if h in (8, 9)
            else None,
        }
    switches = {}
    for arm in ("mixed", "even", "varied"):
        for agent in ("gru", "mlp"):
            runs = [by_fit[arm, agent, i] for i in range(101, 117)]
            switches[f"{arm}_{agent}"] = {
                "bc_time": sum(
                    r[3]["after_dark"] != 11 and r[5]["after_dark"] == 11 for r in runs
                ),
                "optimal_time": sum(
                    r[3]["after_dark"] == 1 and r[5]["after_dark"] == 11 for r in runs
                ),
                "bc_evidence": sum(
                    r[7]["after_dark"] == 11 and r[7]["after_light"] != 11 for r in runs
                ),
                "optimal_evidence": sum(
                    r[7]["after_dark"] == 11 and r[7]["after_light"] == 1 for r in runs
                ),
                "natural_AB_time": sum(
                    r[3]["first"] == r[5]["first"] == 8 for r in runs
                ),
                "natural_AB_evidence": sum(r[7]["first"] == 8 for r in runs),
            }
    varied = {}
    for agent in ("gru", "mlp"):
        for h in (3, 5, 7, 9):

            def values(arm, agent=agent, h=h):
                return [
                    fraction(by_fit[arm, agent, i][h], "wins") for i in range(101, 117)
                ]

            varied[f"{agent}_{h}"] = effect(
                [x - y for x, y in zip(values("varied"), values("mixed"))]
            )
    return {
        "by_condition": outputs,
        "switches": switches,
        "varied_minus_mixed": varied,
        "train_steps": sum(int(r["steps"]) for r in curve),
        "wall_s": sum(float(r["wall_s"]) for r in curve if r["updates"] == "4000"),
        "peak_kib": max(int(r["peak_kib"]) for r in curve),
    }


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
