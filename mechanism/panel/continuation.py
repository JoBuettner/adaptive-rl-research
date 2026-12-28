"""Attainable count after a compulsory sweep at 00, then optimal adaptive play."""

import argparse
import csv
import resource
from functools import cache
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from mechanism.panel.bounds import path
from mechanism.panel.prior import Prior, deploy
from mechanism.types import set_input, trigger


def planner(prior, targets, limit, *, excluded=()):
    @cache
    def best(b):
        # Rows indexed by starting dial position, columns by remaining steps.
        # First choose the best production or measurement at each point.
        counts = [(b & t).bit_count() for t in targets]
        v = np.zeros((4, limit + 1), np.int16)
        v[:, 1:] = np.asarray(counts)[:, None]
        if max(counts) != sum(counts):
            for q, mask in enumerate(prior.queries):
                if q // 4 in excluded:
                    continue
                yes = b & mask
                if yes and yes != b:
                    p = q % 4
                    np.maximum(
                        v[p, 1:],
                        best(yes)[p, :-1] + best(b ^ yes)[p, :-1],
                        out=v[p, 1:],
                    )
        # Permit a SET on either dial before the chosen measurement or guess.
        for bit in (1, 2):
            np.maximum(v[:, 1:], v[[i ^ bit for i in range(4)], :-1], out=v[:, 1:])
        return v

    return best


def controller(o, *, cached=None, anchors=1, initial_sweep=True, excluded=()):
    """Public version of the post-sweep plan for a single small path."""
    if len(o.edges) > 5 or o.episodes != 1 or o.machine.state.resets:
        raise ValueError("use a small single-order panel without resets")
    prior = Prior(o.edges, anchors=anchors)
    targets = prior.targets(o.order)
    best = cached or planner(prior, targets, o.machine.state.steps, excluded=excluded)
    b = prior.all
    for j in range(len(o.edges)) if initial_sweep else ():
        if j in excluded:
            continue
        o = yield trigger(j + 2)
        yes = b & prior.queries[4 * j]
        b = yes if o.last_reading else b ^ yes
    xy = 0
    while True:
        h = o.machine.state.steps
        value = best(b)[xy, h]
        guess, neg = deploy(b, targets, xy, h)
        q = None
        point = -neg
        if guess < value:
            for j, mask in enumerate(prior.queries):
                if j // 4 in excluded:
                    continue
                left = h - 1 - (xy ^ (j % 4)).bit_count()
                yes = b & mask
                if left <= 0 or not yes or yes == b:
                    continue
                if best(yes)[j % 4, left] + best(b ^ yes)[j % 4, left] == value:
                    point = j % 4
                    q = j
                    break
            if q is None:
                raise AssertionError("unattainable value")
        for i, v in enumerate(divmod(point, 2)):
            if o.machine.state.bits[i] != v:
                o = yield set_input(i, v)
        if q is None:
            yield trigger(2 + len(o.edges))
            return
        xy = point
        o = yield trigger(2 + q // 4)
        yes = b & prior.queries[q]
        b = yes if o.last_reading else b ^ yes


def continuation(edges, anchors=1):
    prior = Prior(edges, anchors=anchors)
    targets = prior.targets((0, len(edges)))
    limit = 4 * len(edges) + 6
    pretests = prior.queries[::4]
    groups = [prior.all]
    for mask in pretests:
        groups = [g for b in groups for g in (b & mask, b & ~mask) if g]

    best = planner(prior, targets, limit)
    # Groups are disjoint, so there is no benefit caching across them.
    curve = np.zeros(limit + 1, dtype=np.int32)
    visited = 0
    for b in groups:
        curve[len(edges) :] += best(b)[0, : -len(edges)]
        visited += best.cache_info().currsize
        best.cache_clear()
    assert curve[-1] == prior.all.bit_count() and (np.diff(curve) >= 0).all()
    return curve, visited


def study(out, sizes):
    out.mkdir(exist_ok=True, parents=True)
    for n in sizes:
        if n < 3 or n > 6:
            raise ValueError("choose 3–6 labels")
        for orientation in product(range(2), repeat=n - 1):
            stem = "".join(map(str, orientation))
            dest = out / (stem + ".csv")
            if dest.exists():
                continue
            start = perf_counter()
            values, count = continuation(path(orientation))
            with dest.with_suffix(".tmp").open("w") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["labels", "orientation", "budget", "continue"])
                for h in range(3, len(values)):
                    w.writerow([n, stem, h, values[h]])
            dest.with_suffix(".tmp").replace(dest)
            print(
                stem,
                count,
                round(perf_counter() - start, 3),
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                flush=True,
            )


def collect(root, other, dest):
    with dest.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "labels",
                "orientation",
                "budget",
                "draws",
                "fixed_upper",
                "fixed",
                "skip",
                "greedy",
                "tighter_upper",
                "exact_fixed",
                "script",
                "continue",
            ]
        )
        for n in (4, 5, 6):
            for orientation in product(range(2), repeat=n - 1):
                name = "".join(map(str, orientation)) + ".csv"
                with (root / name).open() as a, (other / name).open() as b:
                    left = list(csv.reader(a))[1:]
                    right = list(csv.reader(b))[1:]
                assert len(left) == len(right) == 4 * (n - 1) + 4
                for x, y in zip(left, right):
                    assert x[:3] == y[:3]
                    writer.writerow([*x, y[-1]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[4, 5, 6])
    p.add_argument("--combine", type=Path, help="Directory from panel.bounds")
    args = p.parse_args()
    study(args.out, args.sizes)
    if args.combine:
        collect(args.combine, args.out, args.out / "paths.csv")
