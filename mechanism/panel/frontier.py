"""Reproduce the exploratory two-reference path comparison in the public simulator."""

import argparse
import csv
import json
import resource
from collections import defaultdict
from itertools import product
from pathlib import Path
from time import perf_counter

from mechanism.panel import continuation, twostage
from mechanism.panel.bounds import path
from mechanism.panel.core import Config, build, initialize, step
from mechanism.panel.play import play
from mechanism.panel.prior import Prior, assignments, controller
from mechanism.types import trigger

METHODS = ("exact_fixed", "two_stage", "adaptive")


def replay(c, stem, script):
    edges = path(map(int, stem))
    order = (0, len(edges))
    prior = Prior(edges, anchors=c.anchors)
    best = continuation.planner(prior, prior.targets(order), c.horizon)
    lists = twostage.study(edges, c.anchors)[c.horizon]
    plans = {code: plan for code, _, _, plan in lists}
    # Group solely for cache eviction. Each policy must pay for its own readings.
    batches = defaultdict(list)
    n = 0
    for bits in product(range(2), repeat=c.labels):
        for ops in assignments(c.sensors, True, c.anchors):
            t = build(c, edges, (order,), bits, ops)
            s = initialize(t)
            code = 0
            for j in range(len(edges)):
                s = step(t, s, trigger(2 + j))[0]
                code |= s.last_reading << j
            batches[code].append((n, t))
            n += 1
    assert n == prior.all.bit_count()
    success, steps, reads = [0] * 3, [0] * 3, [0] * 3
    for batch in batches.values():
        for i, t in batch:
            for j, trace in enumerate(
                (
                    play(t, controller, mode="fixed", anchors=c.anchors, order=script),
                    play(t, twostage.policy, scripts=plans, anchors=c.anchors),
                    play(t, continuation.controller, cached=best, anchors=c.anchors),
                )
            ):
                assert len(trace) <= c.horizon and trace[-1].action == trigger(
                    2 + len(edges)
                )
                success[j] |= trace[-1].reward << i
                steps[j] += len(trace)
                reads[j] += sum(e.reading >= 0 for e in trace[:-1])
        best.cache_clear()
    return [
        {
            "orientation": stem,
            "method": method,
            "draws": n,
            "wins": mask.bit_count(),
            "steps": count,
            "reads": probes,
            "mask": hex(mask),
        }
        for method, mask, count, probes in zip(METHODS, success, steps, reads)
    ]


def load(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def study(bounds, depth, root, out):
    c = Config(6, 15, mixed=True, topology="path", anchors=2)
    root.mkdir(exist_ok=True, parents=True)
    records, timing, curves = [], [], []
    expected = {
        (r["orientation"], int(r["budget"])): r
        for r in load(depth)
        if r["labels"] == "6" and r["anchors"] == "2"
    }
    for orientation in product(range(2), repeat=5):
        stem = "".join(map(str, orientation))
        rows = load(bounds / f"k2-{stem}.csv")
        if [int(r["budget"]) for r in rows] != list(range(3, 27)):
            raise ValueError(f"incomplete bounds for {stem}")
        curves.extend(rows)
        fixed = next(r for r in rows if int(r["budget"]) == c.horizon)
        assert fixed["orientation"] == stem
        script = tuple(map(int, fixed["script"].split()))
        dest = root / (stem + ".json")
        if not dest.exists():
            start = perf_counter()
            scores = replay(c, stem, script)
            runtime = {
                "orientation": stem,
                "seconds": round(perf_counter() - start, 4),
                "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps((scores, runtime)))
            tmp.replace(dest)
        scores, runtime = json.loads(dest.read_text())
        ref = fixed | expected[stem, c.horizon]
        assert [r["method"] for r in scores] == list(METHODS)
        for r in scores:
            assert r["draws"] == int(ref["draws"]) == int(fixed["draws"])
            assert r["wins"] == int(ref[r["method"]])
        print(stem, runtime["seconds"], runtime["peak_kib"], flush=True)
        records.extend(scores)
        timing.append(runtime)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (("bounds", curves), ("replay", records), ("timing", timing)):
        with (out / f"{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bounds", type=Path, required=True)
    p.add_argument(
        "--depth", type=Path, default=Path("results/adaptation/structure/depth.csv")
    )
    args = p.parse_args()
    study(args.bounds, args.depth, args.root, args.out)
