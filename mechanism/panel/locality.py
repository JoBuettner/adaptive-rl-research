"""Upper bound for all agents restricted to a neighborhood, with IID labels."""

import csv
import sys
from math import comb
from pathlib import Path
from statistics import mean, stdev

from mechanism.panel.core import Config, layout

SIZES = (3, 4, 6, 8, 12, 16, 24)
SEEDS = range(90000, 90512)


def components(edges, order, radius):
    """Numbers of edges in the one or two observable target components."""
    seen = set(order)
    selected = set()
    for _ in range(radius):
        selected.update(e for e in edges if seen.intersection(e))
        seen.update(i for e in selected for i in e)
    left = {order[0]}
    while True:
        before = len(left)
        for e in selected:
            if left.intersection(e):
                left.update(e)
        if len(left) == before:
            break
    if order[1] in left:
        return (len(selected),)
    count = sum(i in left for i, _ in selected)
    return (count, len(selected) - count)


def ceiling(sensors, sizes, absolute):
    """Mean probability of correctly producing the order given all local readings."""

    def relative(k):
        # Probability that all k specified edges are XOR.
        if absolute is None:
            return (3 ** (sensors - k) - 1) / (3**sensors - 1)
        return comb(sensors - k, absolute) / comb(sensors, absolute)

    result = 1 - sum(relative(k) for k in sizes) / 2
    if len(sizes) == 2:
        result += relative(sum(sizes)) / 4
    return result


def estimate(series):
    return mean(series), 1.96 * stdev(series) / len(series) ** 0.5


def study(out):
    out.mkdir(exist_ok=True, parents=True)
    with (out / "layouts.csv").open("w") as f, (out / "ceilings.csv").open("w") as g:
        raw = csv.writer(f, lineterminator="\n")
        scores = csv.writer(g, lineterminator="\n")
        raw.writerow(["labels", "edges", "seed", "one", "two", "three"])
        scores.writerow(
            ["labels", "edges", "radius", "mixed", "one", "two", "drop", "half_width"]
        )
        for n in SIZES:
            for extra in sorted({0, min(n - 1, comb(n, 2) - n)}):
                c = Config(n, mixed=True, extra_edges=extra)
                sample = []
                for seed in SEEDS:
                    edges, (order,) = layout(c, seed)
                    counts = [components(edges, order, r) for r in (1, 2, 3)]
                    raw.writerow(
                        [
                            n,
                            c.sensors,
                            seed,
                            *(" ".join(map(str, row)) for row in counts),
                        ]
                    )
                    sample.append(counts)
                for radius, counts in enumerate(zip(*sample), 1):
                    a, b, d = (
                        [ceiling(c.sensors, t, k) for t in counts] for k in (None, 1, 2)
                    )
                    gap, half = estimate([x - y for x, y in zip(a, b)])
                    scores.writerow(
                        [n, c.sensors, radius, mean(a), mean(b), mean(d), gap, half]
                    )


if __name__ == "__main__":
    study(Path(sys.argv[1]))
