"""Fresh layout validation: exact first-order supports and sampled order sequences."""

import argparse
import csv
import json
import resource
from functools import reduce
from operator import xor
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from mechanism.panel.core import Config, generate
from mechanism.panel.locality import ceiling, components
from mechanism.panel.orders import METHODS, evaluate
from mechanism.panel.play import play
from mechanism.panel.prior import Prior, choose_script, controller, sweep, winning
from mechanism.types import Op

DESIGN = (
    (8, 300000, 1024, (5, 12, 20)),
    (10, 310000, 512, (12, 16, 20)),
    (12, 320000, 384, (12, 20)),
)
EXACT = ("fixed", "skip", "library", "greedy")
MULTI = (*METHODS, "library")


def shape(t):
    """Directed tree rooted at X with Y marked. Ignore IDs and allow dial swap."""

    def encode(i, parent, target, reverse):
        children = []
        for a, b in t.edges:
            if i in (a, b) and parent not in (a, b):
                j = a if i == b else b
                sign = ">" if (a == i) ^ reverse else "<"
                children.append(sign + encode(j, i, target, reverse))
        return ("Y" if i == target else "") + "(" + "".join(sorted(children)) + ")"

    x, y = t.orders[0]
    return min(encode(x, -1, y, False), encode(y, -1, x, True))


def latent_index(t):
    """Evaluator only. Cross-check a scalar trial against one enumerated bit."""
    ((j, op),) = [
        (j, r.op) for j, r in enumerate(t.worlds[0].rules[2:-1]) if r.op != Op.XOR
    ]
    return ((2 * j + int(op)) << len(t.settings)) + sum(
        bit << i for i, bit in enumerate(t.settings)
    )


def audit(c, seed):
    t = generate(c, seed)
    x = t.orders[0]
    prior = Prior(t.edges, anchors=1)
    target = prior.targets(x)
    odd = reduce(xor, prior.labels)
    index = latent_index(t)
    count = prior.all.bit_count()
    assert count == 2 * len(t.edges) * (1 << c.labels)
    assert (odd >> index) & 1 == sum(t.settings) % 2 and odd.bit_count() * 2 == count
    script = choose_script(prior, prior.all, t.edges, x, c.horizon)
    row = {
        "labels": c.labels,
        "budget": c.horizon,
        "seed": seed,
        "shape": shape(t),
        "draws": count,
        "local_ceiling": ceiling(len(t.edges), components(t.edges, x, 1), 1),
    }
    masks = {}
    for mode in EXACT:
        choice = script if mode == "library" else sweep(t.edges)
        method = "fixed" if mode == "library" else mode
        wins = winning(prior, target, choice, method, c.horizon)
        masks[mode] = wins
        row[mode] = wins.bit_count()
        row[mode + "_odd"] = (wins & odd).bit_count()
    assert row["library"] >= row["fixed"]
    row["greedy_only"] = (masks["greedy"] & ~masks["library"]).bit_count()
    row["library_only"] = (masks["library"] & ~masks["greedy"]).bit_count()
    multi = {"budget": c.horizon, "seed": seed}
    if c.episodes == 1:
        for mode in EXACT:
            name = "fixed" if mode == "library" else mode
            order = script if mode == "library" else None
            score = play(t, controller, mode=name, anchors=1, order=order)[-1].reward
            assert score == (masks[mode] >> index) & 1
    else:
        for method in MULTI:
            scores, steps, probes = evaluate(t, c, method, seed)
            if method in masks:
                assert int(scores[0]) == (masks[method] >> index) & 1
            multi[method] = scores
            multi[method + "_steps"] = steps
            multi[method + "_probes"] = probes
        assert multi["fresh"][0] == multi["greedy"][0]
    return row, multi


def interval(xs):
    margin = 1.96 * stdev(xs) / len(xs) ** 0.5
    return tuple(round(v, 6) for v in (mean(xs), mean(xs) - margin, mean(xs) + margin))


def effects(rows, multi):
    for n, h in sorted({(int(r["labels"]), int(r["budget"])) for r in rows}):
        pop = [r for r in rows if int(r["labels"]) == n and int(r["budget"]) == h]
        for parity in ("iid", "even", "odd"):

            def rate(r, k, split=parity):
                total = int(r[k])
                if split == "iid":
                    return total / int(r["draws"])
                odd = int(r[k + "_odd"])
                return 2 * (odd if split == "odd" else total - odd) / int(r["draws"])

            for name in (*EXACT, "local_ceiling"):
                if name == "local_ceiling" and parity != "iid":
                    continue
                values = [
                    float(r[name]) if name == "local_ceiling" else rate(r, name)
                    for r in pop
                ]
                gaps = [rate(r, "greedy") - v for r, v in zip(pop, values)]
                yield [
                    n,
                    h,
                    1,
                    parity,
                    len(pop),
                    name,
                    round(mean(values), 6),
                    *interval(gaps),
                ]
    for h in sorted({int(r["budget"]) for r in multi}):
        pop = [r for r in multi if int(r["budget"]) == h]
        for name in MULTI:
            vals = [r[name].count("1") for r in pop]
            gaps = [r["greedy"].count("1") - v for r, v in zip(pop, vals)]
            yield [
                8,
                h,
                6,
                "iid",
                len(pop),
                name,
                round(mean(vals), 6),
                *interval(gaps),
            ]


def collect(parts, out):
    out.mkdir(exist_ok=True, parents=True)
    records = {"graphs": [], "sequences": [], "runtime": []}
    for path in parts:
        data = json.loads(path.read_text())
        for key in ("graphs", "sequences"):
            records[key].extend(data[key])
        records["runtime"].append(data["runtime"])
    for key, rows in records.items():
        with (out / f"{key}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with (out / "effects.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "labels",
                "budget",
                "orders",
                "split",
                "layouts",
                "method",
                "score",
                "greedy_minus_method",
                "low",
                "high",
            ]
        )
        writer.writerows(effects(records["graphs"], records["sequences"]))


def run(root, out, design=DESIGN):
    root.mkdir(exist_ok=True, parents=True)
    parts = []
    for n, start, count, budgets in design:
        for h in budgets:
            c = Config(n, h, 6 if n == 8 else 1, mixed=True, anchors=1)
            for offset in range(0, count, 16):
                a = start + offset
                b = min(start + count, a + 16)
                path = root / f"{n}-{h}-{a}-{b}.json"
                parts.append(path)
                if path.exists():
                    continue
                tic = perf_counter()
                graphs, seqs = zip(*(audit(c, i) for i in range(a, b)))
                stats = {
                    "labels": n,
                    "budget": h,
                    "first": a,
                    "count": b - a,
                    "seconds": round(perf_counter() - tic, 4),
                    "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
                values = {
                    "graphs": graphs,
                    "sequences": seqs if c.episodes > 1 else [],
                    "runtime": stats,
                }
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(values))
                tmp.replace(path)
                print(path.stem, stats["seconds"], flush=True)
    collect(parts, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(
        args.root,
        args.out,
        ((8, 120000, 4, (5, 12)), (10, 120000, 2, (12,))) if args.smoke else DESIGN,
    )
