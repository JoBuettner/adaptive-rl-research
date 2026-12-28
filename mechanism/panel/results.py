"""Recompute paired effects across M8 fits and across fresh evaluation draws."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def paired(values, critical):
    return [mean(values), critical * stdev(values) / len(values) ** 0.5]


def decode(row):
    n = int(row["draws"])
    masks = [int(m, 16) for m in row["masks"].split()]
    if any(v < 0 or v >= (1 << n) for v in masks):
        raise ValueError("invalid score mask")
    return [tuple((m >> i) & 1 for m in masks) for i in range(n)]


def effects(path):
    controls = defaultdict(list)
    for r in read(path / "controls.csv"):
        controls[r["task"]].append(r["none"].count("1"))
        assert r["greedy"][0] == r["fresh"][0]
    groups = defaultdict(dict)
    for row in read(path / "rows.csv"):
        key = row["task"], row["agent"]
        group = groups[key].setdefault(row["condition"], {})
        assert int(row["seed"]) not in group
        group[int(row["seed"])] = decode(row)
    for (task, agent), group in groups.items():
        carry = group["carry"]
        episodes = len(next(iter(carry.values()))[0])
        assert set(carry) == set(range(201, 213))
        per_order = [
            mean([mean(x[j] for x in run) for run in carry.values()])
            for j in range(episodes)
        ]
        for condition in [*group, "delivery"]:
            diff = []
            for seed, values in carry.items():
                reference = (
                    controls[task]
                    if condition == "delivery"
                    else [sum(x) for x in group[condition][seed]]
                )
                assert len(reference) == len(values)
                diff.append([sum(x) - v for x, v in zip(values, reference)])
            effect, fit_half = paired([mean(d) for d in diff], 2.201)
            draw_half = ""
            if task in ("tree", "large"):
                draw_half = round(paired([mean(d) for d in zip(*diff)], 1.96)[1], 6)
            yield [
                task,
                agent,
                condition,
                episodes,
                len(controls[task]),
                round(sum(per_order), 6),
                round(sum(per_order) - effect, 6),
                round(effect, 6),
                round(fit_half, 6),
                draw_half,
                " ".join(f"{r:.5f}" for r in per_order),
            ]


def shape_sensitivity(path):
    rows = read(path / "graphs.csv")
    pairs = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = r["labels"], r["budget"]
        pairs[key][r["shape"]].append(
            (int(r["greedy"]) - int(r["library"])) / int(r["draws"])
        )
    for (n, h), shapes in pairs.items():
        values = [mean(v) for v in shapes.values()]
        yield [
            n,
            h,
            sum(map(len, shapes.values())),
            len(values),
            max(map(len, shapes.values())),
            round(mean(values), 6),
        ]


def fixed_effects(path):
    rows = read(path)
    if {int(r["seed"]) for r in rows} != set(range(330000, 330384)) or len(rows) != 384:
        raise ValueError("expected the complete V4 sample")
    for a, b in [
        ("flexible", "fixed"),
        ("greedy", "fixed"),
        ("greedy", "library"),
        ("fixed", "library"),
    ]:
        diff = []
        by_shape = defaultdict(list)
        for r in rows:
            v = (int(r[a]) - int(r[b])) / int(r["draws"])
            by_shape[r["shape"]].append(v)
            diff.append(v)
        m, gap = paired(diff, 1.96)
        yield [
            a,
            b,
            len(rows),
            len(by_shape),
            sum(v > 0 for v in diff),
            sum(v == 0 for v in diff),
            sum(v < 0 for v in diff),
            *(
                round(v, 6)
                for v in (m, m - gap, m + gap, mean(map(mean, by_shape.values())))
            ),
        ]


if __name__ == "__main__":
    path = Path(sys.argv[1])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if path.name == "fixed.csv":
        writer.writerow(
            [
                "method",
                "comparison",
                "layouts",
                "unique",
                "wins",
                "ties",
                "losses",
                "difference",
                "low",
                "high",
                "equal_shape_difference",
            ]
        )
        writer.writerows(fixed_effects(path))
    elif (path / "controls.csv").exists():
        writer.writerow(
            [
                "task",
                "agent",
                "comparison",
                "orders",
                "draws",
                "carry",
                "reference",
                "difference",
                "seed_half",
                "world_half",
                "by_order",
            ]
        )
        writer.writerows(effects(path))
    else:
        writer.writerow(
            [
                "labels",
                "budget",
                "layouts",
                "unique",
                "max_copies",
                "equal_shape_difference",
            ]
        )
        writer.writerows(shape_sensitivity(path))
