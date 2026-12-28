"""Upper bound when the central instrument is inaccessible on an endpoint path."""

import argparse
import csv
import json
import resource
from itertools import product
from pathlib import Path
from time import perf_counter

from mechanism.panel.bounds import path
from mechanism.panel.continuation import controller, planner
from mechanism.panel.core import Config, build
from mechanism.panel.play import play
from mechanism.panel.prior import Prior, assignments
from mechanism.types import trigger


def audit(c, orientation, limit):
    edges = path(orientation)
    central = (c.sensors // 2,)
    order = (0, c.labels - 1)
    prior = Prior(edges, anchors=c.anchors)
    best = planner(prior, prior.targets(order), limit, excluded=central)
    counts = best(prior.all)[0].tolist()
    steps = total = successes = 0
    for bits in product(range(2), repeat=c.labels):
        for ops in assignments(c.sensors, True, c.anchors):
            trial = build(c, edges, (order,), bits, ops)
            trace = play(
                trial,
                controller,
                cached=best,
                anchors=c.anchors,
                initial_sweep=False,
                excluded=central,
            )
            assert all(e.action != trigger(2 + central[0]) for e in trace)
            steps += len(trace)
            total += 1
            successes += trace[-1].reward
    assert total == prior.all.bit_count() and successes == counts[c.horizon]
    visited = best.cache_info().currsize
    best.cache_clear()
    return counts, total, steps, visited


def run(root, out):
    root.mkdir(exist_ok=True, parents=True)
    records = []
    c = Config(6, 15, mixed=True, anchors=2, topology="path")
    for a, b, d, e in product((0, 1), repeat=4):
        stem = f"{a}{b}x{d}{e}"
        dest = root / (stem + ".json")
        if not dest.exists():
            start = perf_counter()
            counts, total, steps, states = audit(c, (a, b, 0, d, e), 20)
            data = {
                "orientation": stem,
                "draws": total,
                "steps_at_15": steps,
                "states": states,
                "seconds": round(perf_counter() - start, 4),
                "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                **{f"h{h}": counts[h] for h in range(3, 21)},
            }
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(dest)
        row = json.loads(dest.read_text())
        print(stem, row["seconds"], row["peak_kib"], flush=True)
        records.append(row)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.out)
