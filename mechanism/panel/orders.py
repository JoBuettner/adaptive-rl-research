"""Paired development trials on changing orders, separate from the exact path."""

import csv
import resource
import sys
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

from mechanism.panel.core import Config, generate
from mechanism.panel.play import play
from mechanism.panel.prior import controller
from mechanism.types import trigger

METHODS = ("fixed", "skip", "greedy", "fresh", "local", "none", "random", "witness")
BUDGETS = (5, 8, 12, 16, 20, 24)


def uniform(o, seed):
    rng = Random(f"policy/{seed}")
    while True:
        legal = [i for i, v in enumerate(o.machine.mask) if v]
        o = yield rng.choice(legal)


def witness(o, program):
    for seq in program:
        for a in seq:  # noqa: UP028 - caller sends observations back to this generator
            yield a


def evaluate(t, c, name, seed):
    if name == "witness":
        events = play(t, witness, program=t.witnesses)
    elif name == "random":
        events = play(t, uniform, seed=seed)
    else:
        events = play(
            t,
            controller,
            mode="greedy" if name == "fresh" else name,
            anchors=c.anchors,
            mixed=c.mixed,
            memory=name != "fresh",
        )
    scores = [e.reward for e in events if e.boundary]
    assert len(scores) == c.episodes
    probes = sum(
        e.action % 3 == 2 and e.action != trigger(c.sensors + 2) for e in events
    )
    return "".join(map(str, scores)), len(events), probes


def study(out, conditions, seeds):
    out.mkdir(exist_ok=True, parents=True)
    for c in conditions:
        name = f"n{c.labels}-a{c.anchors or 0}-h{c.horizon}-e{c.episodes}"
        dest = out / (name + ".csv")
        if dest.exists():
            continue
        tic = perf_counter()
        with dest.with_suffix(".tmp").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "seed",
                    *(
                        key + suffix
                        for key in METHODS
                        for suffix in ("", "_steps", "_probes")
                    ),
                ]
            )
            for seed in seeds:
                t = generate(c, seed)
                writer.writerow(
                    [
                        seed,
                        *(value for m in METHODS for value in evaluate(t, c, m, seed)),
                    ]
                )
        dest.with_suffix(".tmp").replace(dest)
        print(
            name,
            round(perf_counter() - tic, 4),
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            flush=True,
        )


def pilot():
    return [
        Config(n, h, 6, mixed=True, anchors=k)
        for n, k in ((6, None), (6, 1), (8, 1))
        for h in BUDGETS
    ]


def summarize(out):
    """Treat the entire trial as one paired draw, never resample orders."""
    with (out / "summary.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "condition",
                "worlds",
                "method",
                "score",
                "greedy_minus_method",
                "low",
                "high",
                "steps",
                "probes",
                "first",
                "last",
            ]
        )
        for path in sorted(out.glob("n*-a*-h*-e*.csv")):
            with path.open() as g:
                rows = list(csv.DictReader(g))
            assert len({r["seed"] for r in rows}) == len(rows) > 1
            for key in METHODS:
                wins = [r[key].count("1") for r in rows]
                delta = [r["greedy"].count("1") - w for r, w in zip(rows, wins)]
                mu = mean(delta)
                half = 1.96 * stdev(delta) / len(rows) ** 0.5
                values = [
                    mean(wins),
                    mu,
                    mu - half,
                    mu + half,
                    mean(int(r[key + "_steps"]) for r in rows),
                    mean(int(r[key + "_probes"]) for r in rows),
                    mean(int(r[key][0]) for r in rows),
                    mean(int(r[key][-1]) for r in rows),
                ]
                writer.writerow(
                    [path.stem, len(rows), key, *(round(x, 6) for x in values)]
                )


if __name__ == "__main__":
    study(Path(sys.argv[1]), pilot(), range(100000, 100128))
    summarize(Path(sys.argv[1]))
