"""Stress-test a path with hidden absolute references and distant targets."""

import argparse
import csv
from itertools import permutations, product
from pathlib import Path
from time import perf_counter

import numpy as np

from mechanism.panel.prior import Prior, sweep, winning


def observations(prior, targets):
    """Pack production label and all readings into one unsigned word per system."""
    if len(prior.queries) > 28:
        raise ValueError("packed data supports at most seven sensors")
    n = prior.all.bit_count()

    def column(b):
        raw = b.to_bytes((n + 7) // 8, "little")
        return np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little")[
            :n
        ].astype(np.uint32)

    rows = column(targets[1] | targets[3]) + 2 * column(targets[2] | targets[3])
    for q, b in enumerate(prior.queries):
        rows |= column(b) << (q + 2)
    return rows


def best_counts(rows, subsets):
    """Group by selected readings, then take the most frequent label per group."""
    key = np.sort(rows[None, :] & ((subsets[:, None] << 2) | 3), axis=1)
    # Row offsets keep identical outcomes from different subsets distinct.
    key |= (np.arange(len(subsets), dtype=np.uint32) << 22)[:, None]
    flat = key.ravel()
    starts = np.r_[0, np.flatnonzero(flat[:-1] != flat[1:]) + 1]
    codes = flat[starts] >> 2
    counts = np.diff(np.r_[starts, flat.size])
    groups = np.r_[0, np.flatnonzero(codes[:-1] != codes[1:]) + 1]
    best = np.maximum.reduceat(counts, groups)
    offsets = codes[groups] >> 20
    return np.add.reduceat(
        best, np.r_[0, np.flatnonzero(offsets[:-1] != offsets[1:]) + 1]
    )


def tours(points):
    """Shortest dial tours from 00, retaining each possible last position."""
    costs = {}
    for seq in permutations(points):
        cost = sum((x ^ y).bit_count() for x, y in zip((0,) + seq, seq))
        costs[cost, seq[-1] if seq else None] = seq
    minimum = min(k[0] for k in costs)
    return minimum, tuple(v for k, v in costs.items() if k[0] == minimum)


def final_test(rows, subset, q):
    """All four settings are reachable before q, only three afterwards."""
    prefix = np.uint32(subset ^ (1 << q))
    _, groups = np.unique((rows >> 2) & prefix, return_inverse=True)
    tag = groups * 8 + (((rows >> (q + 2)) & 1) * 4) + (rows & 3)
    counts = np.bincount(tag, minlength=(groups.max() + 1) * 8).reshape(-1, 2, 4)
    stop = counts.sum(1).max(1)
    counts[:, :, (q % 4) ^ 3] = 0
    read = counts.max(2).sum(1)
    return np.maximum(stop, read).sum()


def plan(subset, tour, last=None):
    tests = [
        q for p in tour for q in range(p, subset.bit_length(), 4) if (subset >> q) & 1
    ]
    if last is not None:
        tests.remove(last)
        tests.append(last)
    return tuple(tests)


def fixed_values(prior, targets):
    """Relaxed bound and exact fixed-test optimum for each budget >= 3."""
    rows = observations(prior, targets)
    return fixed_subsets(rows, len(prior.queries))


def fixed_subsets(rows, size, *, omit_zero=False):
    """Optimize a fixed list on a posterior starting at dial position 00.

    If the entire 00 sweep is known, omit those redundant queries.
    """
    if size > 20:
        raise ValueError("NumPy subset enumeration supports at most five sensors")
    routes = [tours(tuple(p for p in range(4) if j & (1 << p))) for j in range(16)]
    travel = np.array([v[0] for v in routes])
    choices = np.arange(1 << size, dtype=np.uint32)
    if omit_zero:
        choices = choices[(choices & sum(1 << i for i in range(0, size, 4))) == 0]
    used = np.bitwise_or.reduce([(choices >> i) & 15 for i in range(0, size, 4)])
    cost = np.bitwise_count(choices) + travel[used]
    counts = np.concatenate(
        [best_counts(rows, choices[j : j + 512]) for j in range(0, len(choices), 512)]
    )
    upper = np.zeros(size + 7, dtype=int)
    np.maximum.at(upper, cost + 1, counts)
    upper = np.maximum.accumulate(upper)

    exact = np.zeros_like(upper)
    scripts = [() for _ in upper]
    for h in range(3, len(upper)):
        # With three spare actions every target is affordable. With one spare
        # action the last read can be deleted. Only two spare actions require
        # optimizing a decision to stop versus taking one last reading.
        full = int(np.argmax(np.where(cost <= h - 3, counts, -1)))
        exact[h] = counts[full]
        scripts[h] = plan(int(choices[full]), routes[used[full]][1][0])
        candidates = np.flatnonzero((cost == h - 2) & (counts > exact[h]))
        for idx in candidates[np.argsort(-counts[candidates])]:
            if counts[idx] <= exact[h]:
                break
            subset = int(choices[idx])
            for tour in routes[used[idx]][1]:
                for q in range(tour[-1], size, 4):
                    if not (subset >> q) & 1:
                        continue
                    wins = final_test(rows, subset, q)
                    if wins > exact[h]:
                        exact[h] = wins
                        scripts[h] = plan(subset, tour, q)
        assert upper[h - 2] <= exact[h] <= upper[h - 1]
    return upper, exact, scripts


def path(orientation):
    return tuple((j + 1, j) if b else (j, j + 1) for j, b in enumerate(orientation))


def run(edges, anchors=1):
    prior = Prior(edges, anchors=anchors)
    targets = prior.targets((0, len(edges)))
    upper, exact, scripts = fixed_values(prior, targets)
    for h in range(3, len(upper)):
        values = [
            winning(prior, targets, sweep(edges), mode, h).bit_count()
            for mode in ("fixed", "skip", "greedy")
        ]
        assert values[0] <= exact[h] <= upper[h] <= prior.all.bit_count()
        yield (
            h,
            prior.all.bit_count(),
            upper[h],
            *values,
            upper[h - 1],
            exact[h],
            " ".join(map(str, scripts[h])),
        )


def study(out, sizes, anchors=1):
    out.mkdir(exist_ok=True, parents=True)
    for n in sizes:
        if n < 3 or n > 6 or not 1 <= anchors < n:
            raise ValueError("choose 3–6 labels and 1 to S absolute instruments")
        for orientation in product(range(2), repeat=n - 1):
            stem = "".join(map(str, orientation))
            dest = out / (("" if anchors == 1 else f"k{anchors}-") + stem + ".csv")
            if dest.exists():
                continue
            start = perf_counter()
            rows = list(run(path(orientation), anchors))
            with dest.with_suffix(".tmp").open("w") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(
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
                    ]
                )
                for row in rows:
                    w.writerow([n, stem, *row])
            dest.with_suffix(".tmp").replace(dest)
            print(stem, round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[4, 5, 6])
    p.add_argument("--anchors", type=int, default=1)
    args = p.parse_args()
    study(args.out, args.sizes, args.anchors)
