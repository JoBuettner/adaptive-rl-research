"""Replay the two certificate policies in the scalar simulator on every path."""

import csv
import resource
import sys
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

from mechanism.panel.bounds import path
from mechanism.panel.continuation import controller as continuation
from mechanism.panel.continuation import planner
from mechanism.panel.core import Config, build, initialize, step
from mechanism.panel.play import play
from mechanism.panel.prior import Prior, assignments, controller
from mechanism.types import trigger


def verify(orientation, rows):
    n = len(orientation) + 1
    edges = path(map(int, orientation))
    c = Config(n, 4 * n + 2, mixed=True, anchors=1)
    target = (0, n - 1)
    prior = Prior(edges, anchors=1)
    value = planner(prior, prior.targets(target), c.horizon)
    # Group trials by first readings for cache locality only. The policy
    # receives the same initial panel and has to actually take all readings.
    groups = defaultdict(list)
    for bits in product(range(2), repeat=n):
        for ops in assignments(len(edges), True, 1):
            t = build(c, edges, (target,), bits, ops)
            # Cache clearing need only happen between orientations, but avoid
            # holding every state at once by grouping on initial outcomes.
            s = initialize(t)
            readings = []
            for j in range(len(edges)):
                s = step(t, s, trigger(j + 2))[0]
                readings.append(s.last_reading)
            groups[tuple(readings)].append(t)
    count = sum(map(len, groups.values()))
    assert count == prior.all.bit_count()
    success = [[0, 0] for _ in rows]
    steps = 0
    for trials in groups.values():
        for r, wins in zip(rows, success):
            h = int(r["budget"])
            script = tuple(map(int, r["script"].split()))
            for t in trials:
                world = replace(t.worlds[0], horizon=h)
                instance = replace(t, worlds=(world,))
                fixed = play(
                    instance, controller, mode="fixed", order=script, anchors=1
                )
                adaptive = play(instance, continuation, cached=value)
                wins[0] += fixed[-1].reward
                wins[1] += adaptive[-1].reward
                steps += len(fixed) + len(adaptive)
        value.cache_clear()
    for r, wins in zip(rows, success):
        if count != int(r["draws"]) or wins != [
            int(r["exact_fixed"]),
            int(r["continue"]),
        ]:
            raise AssertionError((r, wins))
    return len(rows) * count * 2, steps


def study(source, out):
    out.mkdir(exist_ok=True, parents=True)
    by_layout = defaultdict(list)
    with source.open() as f:
        for r in csv.DictReader(f):
            by_layout[r["orientation"]].append(r)
    for name, rows in by_layout.items():
        dest = out / (name + ".csv")
        if dest.exists():
            continue
        tic = perf_counter()
        trials, steps = verify(name, rows)
        stats = [
            name,
            trials,
            steps,
            round(perf_counter() - tic, 4),
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ]
        with dest.with_suffix(".tmp").open("w") as f:
            csv.writer(f, lineterminator="\n").writerow(stats)
        dest.with_suffix(".tmp").replace(dest)
        print(*stats, flush=True)
    with (out / "replay.csv").open("w") as f:
        f.write("orientation,trials,steps,seconds,peak_kib\n")
        for name in by_layout:
            f.write((out / (name + ".csv")).read_text())


if __name__ == "__main__":
    study(Path(sys.argv[1]), Path(sys.argv[2]))
