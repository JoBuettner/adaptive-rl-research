"""Recompute adaptation effects from stored traces and cross-check scalar outcomes."""

import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from mechanism.evaluate import census
from mechanism.evaluation.adaptation import TASKS, conditions
from mechanism.reference.simulator import initialize, step
from mechanism.training.data import canonical


def interval(xs):
    if len(xs) == 1:
        return {"runs": xs}
    assert len(xs) == 5
    hw = 2.776 * stdev(xs) / len(xs) ** 0.5
    return {"runs": xs, "mean": mean(xs), "low": mean(xs) - hw, "high": mean(xs) + hw}


def replay(w, actions):
    s = initialize(w)
    events = []
    for a in actions:
        if s.terminal or s.steps == 0:
            break
        s = step(w, s, a)[0]
        events.append((s.bits, s.damaged))
    return int(s.terminal), events


def analyze(folder):
    grouped = defaultdict(dict)
    with (folder / "adaptation.csv").open() as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in ("task", "agent", "seed", "condition", "memory"))
            assert r["code"] not in grouped[key]
            grouped[key][r["code"]] = (
                int(r["win"]),
                list(map(int, r["actions"].split())),
            )
    worlds = {
        (task, k): {
            "".join(str(v) for _, v in i.signature): canonical(i.world)
            for i in census(c)
        }
        for task, spec in TASKS.items()
        for k, c in conditions(spec).items()
    }
    report = defaultdict(lambda: defaultdict(dict))
    for (task, agent, seed, cond, memory), records in grouped.items():
        cases = worlds[task, cond]
        assert cases.keys() == records.keys()
        scores = report[f"{task}_{agent}"]
        traces = {}
        for code, (win, actions) in records.items():
            success, events = replay(cases[code], actions)
            assert win == success and len(events) == len(actions)
            assert win or len(actions) == cases[code].horizon
            traces[code] = events
        scores[f"{cond}_{memory}"][seed] = mean(v[0] for v in records.values())
        if memory != "carry":
            continue
        scores[f"{cond}_resets"][seed] = mean(
            a.count(15 * TASKS[task].stages) for _, a in records.values()
        )
        scores[f"{cond}_probes"][seed] = mean(
            sum(v % 15 in (8, 11) for v in a) for _, a in records.values()
        )
        if cond != "base":
            continue
        # Independently draw a complete script from the same policy on another
        # uniform latent draw (including chance matches), then ignore feedback.
        scores["yoked"][seed] = mean(
            replay(w, a)[0] for w in cases.values() for _, a in records.values()
        )
        if task == "transfer":
            for bit, label in enumerate(("even", "odd")):
                scores[label][seed] = mean(
                    win
                    for code, (win, _) in records.items()
                    if sum(int(k).bit_count() for k in code) % 2 == bit
                )
        changed = eligible = 0
        for left, right in combinations(cases, 2):
            a, b = records[left][1], records[right][1]
            for t, (x, y) in enumerate(zip(traces[left], traces[right])):
                assert a[t] == b[t], "different decision with identical history"
                if x != y:
                    if a[t] % 15 in (8, 11) and min(len(a), len(b)) > t + 1:
                        eligible += 1
                        changed += int(a[t + 1] != b[t + 1])
                    break
        scores["differing_probe_pairs"][seed] = eligible
        scores["changed_next"][seed] = changed
    result = {}
    for key, scores in report.items():
        base = scores["base_carry"]
        for contrast in ("base_reset", "base_erase", "yoked"):
            if contrast in scores:
                scores[f"gain_over_{contrast}"] = {
                    s: v - scores[contrast][s] for s, v in base.items()
                }
        if not key.startswith("transfer"):
            scores["gain_over_exact_fixed"] = {s: v - 0.75 for s, v in base.items()}
        result[key] = {
            metric: interval([rows[s] for s in sorted(base)])
            for metric, rows in scores.items()
        }
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
