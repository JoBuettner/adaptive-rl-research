"""Recompute all comparisons from paired public-study CSVs using the stdlib."""
import csv
import json
from pathlib import Path
import random
from statistics import fmean, median
import sys


def contrast(deltas):
    """Positive favors the adaptive arm. Paired percentile bootstrap by world."""
    rng = random.Random(301)
    means = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(5000))
    return dict(gain=fmean(deltas), low=means[125], high=means[4874],
                wins=sum(d > 0 for d in deltas), losses=sum(d < 0 for d in deltas))


def read(folder, name):
    with (folder / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def paired(rows, index, key):
    groups = {}
    for row in rows:
        values = groups.setdefault(row["policy"], {})
        assert row[index] not in values
        values[row[index]] = float(row[key])
    ids = sorted(next(iter(groups.values())))
    assert all(sorted(v) == ids for v in groups.values())
    return {p: [v[i] for i in ids] for p, v in groups.items()}


def analyze(folder):
    locks = read(folder, "OpenLock")
    assert all(r["opened"] == r["credited"] for r in locks)
    summary = {}
    for size in "34":
        rows = [r for r in locks if r["scenario"].endswith(size)]
        attempts = [int(r["attempts"]) for r in rows]
        summary["lock" + size] = dict(n=len(rows), solved=sum(int(r["success"]) for r in rows),
                                      mean=fmean(attempts), worst=max(attempts))
    graphs = read(folder, "causalverse")
    for t in (0, 1, 3, 10):
        scores = paired(graphs, "index", f"shd{t}")
        table = summary[f"shd{t}"] = {}
        for arm, values in scores.items():
            table[arm] = dict(n=len(values), mean=fmean(values), correct=values.count(0))
            if t in (3, 10) and arm in ("passive", "round_robin", "first_cycle"):
                table[arm].update(contrast([a - b for a, b in zip(values, scores["eig"])]))
    signals = read(folder, "boxing-gym")
    for key in ("mse", "mae"):
        scores = paired(signals, "seed", key)
        table = summary[key] = {}
        for arm, values in scores.items():
            table[arm] = dict(n=len(values), mean=fmean(values), median=median(values),
                              worst_share=max(values) / sum(values))
            if arm != "refine":
                table[arm].update(contrast([a - b for a, b in zip(values, scores["refine"])]))
    return summary


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    summary = analyze(folder)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for metric, rows in summary.items():
        print(metric, rows)
