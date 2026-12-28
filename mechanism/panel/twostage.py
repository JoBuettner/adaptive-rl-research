"""One opportunity to revise a fixed list after seeing the entire first sweep."""

import argparse
import csv
import json
import resource
from collections import defaultdict
from itertools import product
from pathlib import Path
from time import perf_counter

from mechanism.panel.bounds import fixed_subsets, observations, path
from mechanism.panel.core import Config, build
from mechanism.panel.play import play
from mechanism.panel.prior import Prior, assignments, controller, winning
from mechanism.types import trigger


def groups(prior):
    """Split by readings at 00. The first sensor is the low bit of the code."""
    for code in range(1 << (len(prior.queries) // 4)):
        b = prior.all
        for j, mask in enumerate(prior.queries[::4]):
            b &= mask if (code >> j) & 1 else ~mask
        if b:
            yield code, b


def study(edges, anchors=1):
    prior = Prior(edges, anchors=anchors)
    size = len(edges)
    targets = prior.targets((0, size))
    data = observations(prior, targets)
    curves = {h: [] for h in range(size + 3, 4 * size + 7)}
    for code, b in groups(prior):
        rows = data[[i for i in range(len(data)) if (b >> i) & 1]]
        _, best, plans = fixed_subsets(rows, 4 * size, omit_zero=True)
        for h, row in curves.items():
            rest = h - size
            script = plans[rest]
            hits = winning(prior, targets, script, "fixed", rest, b)
            assert hits.bit_count() == best[rest]
            row.append((code, b.bit_count(), hits.bit_count(), script))
    return curves


def policy(obs, *, scripts, anchors=1):
    """Get the first readings before choosing the layout's continuation list."""
    history = [obs]
    code = 0
    for j in range(len(obs.edges)):
        obs = yield trigger(2 + j)
        code |= obs.last_reading << j
        history.append(obs)
    # Reconstruct the controller's belief from public feedback alone.
    sweep = tuple(range(0, 4 * len(obs.edges), 4))
    agent = controller(
        history[0], mode="fixed", anchors=anchors, order=sweep + scripts[code]
    )
    a = next(agent)
    for j, reading in enumerate(history[1:]):
        assert a == trigger(2 + j)
        a = agent.send(reading)
    while True:
        obs = yield a
        a = agent.send(obs)


def verify(rows):
    c = Config(6, 20, mixed=True, anchors=1)
    draws = wins = steps = 0
    for orientation in product(range(2), repeat=5):
        stem = "".join(map(str, orientation))
        edges = path(orientation)
        block = [r for r in rows if r["orientation"] == stem]
        scripts = {r["readings"]: tuple(map(int, r["script"].split())) for r in block}
        actual = defaultdict(lambda: [0, 0])
        for bits in product(range(2), repeat=6):
            for ops in assignments(5, True, 1):
                t = build(c, edges, ((0, 5),), bits, ops)
                trace = play(t, policy, scripts=scripts)
                code = sum(e.reading << j for j, e in enumerate(trace[:5]))
                actual[code][0] += 1
                actual[code][1] += trace[-1].reward
                draws += 1
                wins += trace[-1].reward
                steps += len(trace)
        assert dict(actual) == {r["readings"]: [r["draws"], r["wins"]] for r in block}
    return draws, wins, steps


def run(root, out, paths):
    root.mkdir(exist_ok=True, parents=True)
    with paths.open() as f:
        baseline = {(r["orientation"], int(r["budget"])): r for r in csv.DictReader(f)}
    aggregate, detail = [], []
    for n in (4, 5, 6):
        for orientation in product(range(2), repeat=n - 1):
            stem = "".join(map(str, orientation))
            dest = root / (stem + ".json")
            if not dest.exists():
                start = perf_counter()
                curves = study(path(orientation))
                elapsed = round(perf_counter() - start, 4)
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps((curves, elapsed, peak)))
                tmp.replace(dest)
            curves, elapsed, peak = json.loads(dest.read_text())
            print(stem, elapsed, peak, flush=True)
            for budget, groups_at_h in curves.items():
                h = int(budget)
                row = baseline[stem, h]
                total = sum(v[2] for v in groups_at_h)
                assert sum(v[1] for v in groups_at_h) == int(row["draws"])
                assert total <= int(row["continue"])
                aggregate.append(
                    {
                        "labels": n,
                        "orientation": stem,
                        "budget": h,
                        "draws": row["draws"],
                        "fixed": row["exact_fixed"],
                        "two_stage": total,
                        "adaptive": row["continue"],
                        "seconds_all_budgets": elapsed,
                        "peak_kib": peak,
                    }
                )
                if n == 6 and h == 20:
                    for code, draws, wins, script in groups_at_h:
                        detail.append(
                            {
                                "orientation": stem,
                                "readings": code,
                                "draws": draws,
                                "wins": wins,
                                "script": " ".join(map(str, script)),
                            }
                        )
    print("Scalar replay (draws, wins, steps)", verify(detail), flush=True)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (("two_stage", aggregate), ("lists", detail)):
        with (out / f"{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--paths", type=Path, default=Path("results/adaptation/structure/paths.csv")
    )
    args = p.parse_args()
    run(args.root, args.out, args.paths)
