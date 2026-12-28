"""Audit where adaptive experiment selection helps on directed paths."""

import argparse
import resource
from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

from mechanism.panel import bounds, continuation
from mechanism.panel.pressure import DATA, write
from mechanism.panel.prior import Prior, deploy, winning
from mechanism.panel.results import read


def short_curve(prior, targets, limit):
    """Unrestricted finite-horizon search. Include all affordable experiments."""

    @cache
    def best(b, xy, left):
        result = deploy(b, targets, xy, left)[0]
        if left <= 2 or result == b.bit_count():
            # A final measurement with time only to produce cannot change delivery.
            return result
        for q, mask in enumerate(prior.queries):
            p = q % 4
            after = left - 1 - (p ^ xy).bit_count()
            if after < 2:
                continue
            yes = b & mask
            if yes and yes != b:
                result = max(result, best(yes, p, after) + best(b ^ yes, p, after))
        return result

    curve = {h: best(prior.all, 0, h) for h in range(3, limit + 1)}
    best.cache_clear()
    return curve


def previous():
    """Previously certified fixed counts and optimal continuations after a 00 sweep."""
    fixed, sweep = {}, {}
    for r in read(DATA / "structure/paths.csv"):
        key = (int(r["labels"]), 1, r["orientation"], int(r["budget"]))
        fixed[key] = r
        sweep[key] = int(r["continue"])
    for r in read(DATA / "frontier/bounds.csv"):
        fixed[6, 2, r["orientation"], int(r["budget"])] = r
    for r in read(DATA / "structure/depth.csv"):
        if r["anchors"] == "2":
            sweep[int(r["labels"]), 2, r["orientation"], int(r["budget"])] = int(
                r["adaptive"]
            )
    return fixed, sweep


def orientation(n, k, stem, fixed, sweep, bank=None):
    edges = bounds.path(map(int, stem))
    prior = Prior(edges, anchors=k)
    targets = prior.targets((0, n - 1))
    total = prior.all.bit_count()
    if (n, k, stem, 3) not in fixed:
        if bank is None:
            rows = {r[0]: (r[-2], r[-1], r[5]) for r in bounds.run(edges, k)}
        else:
            rows = {
                int(r["budget"]): (int(r["exact_fixed"]), r["script"], int(r["greedy"]))
                for r in read(bank / f"k{k}-{stem}.csv")
            }
    else:
        rows = {}
        for h in range(3, 4 * n + 3):
            r = fixed[n, k, stem, h]
            assert int(r["draws"]) == total
            rows[h] = (int(r["exact_fixed"]), r["script"], int(r["greedy"]))
    exact = short_curve(prior, targets, 7)
    if n <= 4:
        solve = continuation.planner(prior, targets, max(rows))
        curve = solve(prior.all)[0]
        assert all(curve[h] == v for h, v in exact.items())
        exact = {h: int(curve[h]) for h in rows}
        solve.cache_clear()
    for h in range(3, 4 * n + 3):
        value, script, greedy = rows[h]
        listed = tuple(map(int, script.split()))
        assert winning(prior, targets, listed, "fixed", h).bit_count() == value
        assert winning(prior, targets, (), "greedy", h).bit_count() == greedy
        post = sweep.get((n, k, stem, h)) if h >= n else None
        lower = max(value, greedy, post or 0)
        upper = exact.get(h, total)
        assert lower <= upper
        if h in exact:
            lower = upper
        yield {
            "labels": n,
            "anchors": k,
            "orientation": stem,
            "budget": h,
            "draws": total,
            "fixed": value,
            "greedy": greedy,
            "post_sweep": post,
            "lower": lower,
            "upper": upper,
            "script": script,
        }


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["labels"], r["anchors"], r["budget"]].append(r)
    for (n, k, h), group in sorted(groups.items()):
        assert len(group) == 2 ** (n - 1)
        gaps = [(r["lower"] - r["fixed"]) / r["draws"] for r in group]
        yield dict(
            labels=n,
            anchors=k,
            budget=h,
            layouts=len(group),
            **{
                key: mean(r[key] / r["draws"] for r in group)
                for key in ("fixed", "greedy", "lower", "upper")
            },
            gap=mean(gaps),
            minimum=min(gaps),
            maximum=max(gaps),
            exact=int(all(r["lower"] == r["upper"] for r in group)),
        )


def study(dest, bank=None):
    fixed, sweep = previous()
    dest.mkdir(parents=True, exist_ok=True)
    records, times = [], []
    for n, k in product(range(3, 7), (1, 2)):
        t = perf_counter()
        for bits in product("01", repeat=n - 1):
            stem = "".join(bits)
            records.extend(
                orientation(n, k, stem, fixed, sweep, bank if k == 2 else None)
            )
        stats = {
            "labels": n,
            "anchors": k,
            "seconds": round(perf_counter() - t, 3),
            "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        times.append(stats)
        print(stats, flush=True)
    write(dest / "layouts.csv", records)
    write(dest / "curves.csv", summarize(records))
    write(dest / "timing.csv", times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--bank", type=Path, help="Optional precomputed panel.bounds for k=2, sizes 3–5"
    )
    args = parser.parse_args()
    study(args.out, args.bank)
