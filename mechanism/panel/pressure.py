"""Public-history diagnostics at paired deadlines. No extra reward or policy input."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import mean

from mechanism.panel import prior, readout
from mechanism.panel.core import Config, generate, initialize, observe
from mechanism.panel.exact import Census, cases
from mechanism.panel.play import play
from mechanism.panel.results import read
from mechanism.types import set_input, trigger

DATA = Path(__file__).resolve().parents[2] / "results/adaptation"
BUDGETS = {"tiny": (5, 7, 9, 14), "path": (10, 15, 24)}
READS = (trigger(2), trigger(3))
OTHER = tuple(set_input(i, v) for i in range(2) for v in range(2)) + (trigger(4),)
ACTIONS = (*OTHER[:-1], *READS, OTHER[-1])
LOSSES = ("missed", "unnecessary", "sensor", "dial", "delivery")


def decision(census, belief, xy, left):
    """Integer wins for each primitive now, allowing all feedback from then on."""
    if not 1 <= left <= census.horizon or not belief or belief & ~census.all:
        raise ValueError("need a possible belief and a valid time remaining")
    counts = census.first(belief, xy=xy)
    return {a: int(v[left]) for a, v in zip(ACTIONS, counts, strict=True)}


def decisions(census, events):
    """Value of reading now vs the best SET or delivery now. SET can lead to later probes."""
    belief, xy = census.all, 0
    for event in events:
        a = event.action
        q = decision(census, belief, xy, event.steps_left)
        probe, other = (max(q[i] for i in actions) for actions in (READS, OTHER))
        n = belief.bit_count()
        # Decompose regret into the choice of action class and the choice within it.
        yield {
            "left": event.steps_left,
            "action": a,
            "compatible": n,
            "best_read": probe,
            "best_other": other,
            "selected": q[a],
            "advantage": (probe - other) / n,
            "missed": max(probe - other, 0) / n if a not in READS else 0,
            "unnecessary": max(other - probe, 0) / n if a in READS else 0,
            "sensor": (probe - q[a]) / n if a in READS else 0,
            "dial": (other - q[a]) / n if a in OTHER[:-1] else 0,
            "delivery": (other - q[a]) / n if a == OTHER[-1] else 0,
        }
        site, mode = divmod(a, 3)
        if a in READS:
            yes = belief & census.yes[4 * (site - 2) + xy]
            belief = yes if event.reading else belief ^ yes
            if not belief:
                raise ValueError("impossible public reading")
        elif site < 2:
            xy = 2 * mode + xy % 2 if site == 0 else xy // 2 * 2 + mode


def memory_reference(census, h):
    """Optimal success after read, change one dial, reread. Average over four prefixes."""
    keep = forget = 0
    for sensor in (0, 4):
        for xy in (1, 2):
            last = census.yes[sensor + xy]
            first = census.yes[sensor]
            for b in (last, census.all ^ last):
                forget += int(census.value(b, xy)[h - 3])
                for old in (first, census.all ^ first):
                    keep += int(census.value(b & old, xy)[h - 3])
    total = 4 * census.all.bit_count()
    return keep / total, forget / total


def worlds(suite, h, start=81000, samples=128):
    if suite == "tiny":
        return list(cases(True, h))
    if suite != "path" or samples < 1:
        raise ValueError("use tiny or path and a positive sample count")
    c = Config(6, h, mixed=True, anchors=2, topology="path")
    return [generate(c, i) for i in range(start, start + samples)]


def references(suite, h, census=None):
    """Fixed scripts chosen only from the public orientation, prior and budget."""
    if suite == "tiny":
        (row,) = [
            r
            for r in read(DATA / "panel/tiny.csv")
            if r["mixed"] == "1" and int(r["budget"]) == h
        ]
        return {
            "fixed": partial(census.policy, script=tuple(map(int, row["script"]))),
            "greedy": partial(prior.controller, mode="greedy"),
            "optimal": census.policy,
        }
    scripts = {
        r["orientation"]: tuple(map(int, r["script"].split()))
        for r in read(DATA / "frontier/bounds.csv")
        if int(r["budget"]) == h
    }

    def fixed(o):
        key = "".join(str(int(x > y)) for x, y in o.edges)
        return prior.controller(o, mode="fixed", order=scripts[key], anchors=2)

    return {
        "fixed": fixed,
        "greedy": partial(prior.controller, mode="greedy", anchors=2),
    }


def diagnose(t, events, *, suite, census=None):
    """Separate evidence, feasible answer and chosen answer from actual trial reward."""
    if not events or not events[-1].boundary:
        raise ValueError("expected a complete trajectory")
    x = readout.audit(
        observe(t, initialize(t)), events, anchors=2 if suite == "path" else None
    )
    result = {
        "win": events[-1].reward,
        "steps": len(events),
        "reads": x["reads"],
        "predictable": x["predictable"],
        **{k: x[k] / x["compatible"] for k in ("free", "feasible", "chosen")},
    }
    if suite == "tiny":
        steps = list(decisions(census, events))
        result.update({k: sum(d[k] for d in steps) for k in LOSSES})
        for key, sign in (("useful", 1), ("costly", -1)):
            subset = [d for d in steps if d["advantage"] * sign > 0]
            result[key] = len(subset)
            result[key + "_reads"] = sum(d["action"] in READS for d in subset)
    return result


def evaluate(suite, policies=None, *, start=81000, samples=128, checkpoints=()):
    """Yield matched per-world rows. Use deterministic public policy generators as in play.play."""
    census = Census(True) if suite == "tiny" else None
    checkpoints = list(checkpoints)
    names = [name for name, _ in checkpoints]
    if len(set(names)) != len(names):
        raise ValueError("duplicate checkpoint name")
    for h in BUDGETS[suite]:
        trials = worlds(suite, h, start, samples)
        methods = references(suite, h, census)
        for name, policy in (policies or {}).items():
            if name in methods:
                raise ValueError(f"duplicate policy {name}")
            methods[name] = policy
        for name, policy in methods.items():
            for i, t in enumerate(trials):
                yield row(name, i, t, play(t, policy), suite, h, census, start)
        if set(names).intersection(methods):
            raise ValueError("checkpoint name overlaps a reference or custom policy")
        for name, model in checkpoints:
            for i, (t, events) in enumerate(zip(trials, model(trials), strict=True)):
                yield row(name, i, t, events, suite, h, census, start)


def row(name, i, t, events, suite, h, census, start):
    return {
        "suite": suite,
        "budget": h,
        "policy": name,
        "draw": i if suite == "tiny" else start + i,
        **diagnose(t, events, suite=suite, census=census),
        "actions": " ".join(str(e.action) for e in events),
    }


def queries(row):
    """Use the same sensor × dial-position numbering as Census.yes."""
    xy = 0
    for a in map(int, row["actions"].split()):
        site, mode = divmod(a, 3)
        if a in READS:
            yield 4 * (site - 2) + xy
        elif site < 2:
            xy = 2 * mode + xy % 2 if site == 0 else xy // 2 * 2 + mode


def branching(group):
    """Minimum fraction of traces incompatible with a single list plus early stopping."""
    plans = [tuple(queries(row)) for row in group]
    # An optimal covering list can be truncated to its longest covered trace.
    covered = max(sum(seq == plan[: len(seq)] for seq in plans) for plan in set(plans))
    return 1 - covered / len(group)


def selection(census, group, h):
    """Compare the policy's test tree to its best individual list, with optimal stopping."""
    plans = {r["draw"]: tuple(queries(r)) for r in group}
    n = census.all.bit_count()
    if len(group) != n or set(plans) != set(range(n)):
        raise ValueError("need a complete deterministic census")

    def value(b, xy, left, depth, fixed=None):
        if not b:
            return 0
        if fixed is None:
            # One public history must imply the same next query (or stop).
            choices = {
                plan[depth] if depth < len(plan) else None
                for i, plan in plans.items()
                if b & (1 << i)
            }
            if len(choices) != 1:
                raise ValueError("expected a deterministic public policy")
            q = choices.pop()
        else:
            q = fixed[depth] if depth < len(fixed) else None
        stop = int(census.stop(b, xy)[left])
        if q is None:
            return stop
        target = q % 4
        remaining = left - 1 - (xy ^ target).bit_count()
        if remaining < 1:
            return stop
        yes = b & census.yes[q]
        follow = sum(
            value(part, target, remaining, depth + 1, fixed) for part in (yes, b ^ yes)
        )
        return max(stop, follow)

    tree = value(census.all, 0, h, 0)
    best = max(value(census.all, 0, h, 0, order) for order in set(plans.values()))
    return {
        "tree": tree / n,
        "best_used_list": best / n,
        "selection_gain": (tree - best) / n,
    }


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["suite"], r["budget"], r["policy"]].append(r)
    census = Census(True) if any(k[0] == "tiny" for k in groups) else None
    for (suite, h, name), group in groups.items():
        stats = {
            k: mean(float(x[k]) for x in group)
            for k in group[0]
            if k not in ("suite", "budget", "policy", "draw", "actions")
        }
        if suite == "tiny":
            stats["branching"] = branching(group)
            stats.update(selection(census, group, h))
        for key in ("useful", "costly"):
            if key in stats:
                count = stats[key]
                stats[key + "_rate"] = stats[key + "_reads"] / count if count else ""
        yield {
            "suite": suite,
            "budget": h,
            "policy": name,
            "draws": len(group),
            **stats,
        }


def write(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=first, lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def metadata(models, folders):
    for (name, _), folder in zip(models, folders, strict=True):
        settings = json.loads((folder / "settings.json").read_text())
        default = (
            [3, 5, 7, 9]
            if settings["split"] == "varied"
            else [settings["world"]["horizon"]]
        )
        yield {
            "policy": name,
            "agent": settings["training"]["agent"],
            "seed": settings["training"]["seed"],
            "split": settings["split"],
            "deadlines": " ".join(map(str, settings.get("deadlines", default))),
            "updates": settings["updates"],
            "sha256": hashlib.sha256(
                (folder / "model.msgpack").read_bytes()
            ).hexdigest(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=BUDGETS, default="tiny")
    parser.add_argument("--start", type=int, default=81000, help="First path draw")
    parser.add_argument("--samples", type=int, default=128, help="Number of path draws")
    parser.add_argument("--checkpoint", type=Path, nargs="+", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("use an empty output directory")
    models = []
    if args.checkpoint:
        from mechanism.panel.policy_checks import frozen

        models = frozen(args.suite, args.checkpoint)
    rows = list(
        evaluate(args.suite, start=args.start, samples=args.samples, checkpoints=models)
    )
    summary = list(summarize(rows))
    extra = {}
    if models:
        extra["checkpoints.csv"] = list(metadata(models, args.checkpoint))
    if models and args.suite == "tiny":
        from mechanism.panel.policy_checks import interventions

        extra["interventions.csv"] = list(interventions(models))
    if models and args.suite == "path":
        from mechanism.panel.policy_checks import familiarity

        extra["familiarity.csv"] = list(familiarity(models))
    args.out.mkdir(exist_ok=True, parents=True)
    for filename, records in extra.items():
        write(args.out / filename, records)
    write(args.out / "trials.csv", rows)
    write(args.out / "summary.csv", summary)
    print("steps  policy  win  readings  predictable  free  feasible  chosen")
    for r in summary:
        print(
            r["budget"],
            r["policy"],
            *(
                f"{r[k]:.3f}"
                for k in ("win", "reads", "predictable", "free", "feasible", "chosen")
            ),
        )
    if args.suite == "tiny":
        print("steps  policy  branching  tree  best_used_list  selection_gain")
        for r in summary:
            print(
                r["budget"],
                r["policy"],
                *(
                    f"{r[k]:.3f}"
                    for k in ("branching", "tree", "best_used_list", "selection_gain")
                ),
            )


if __name__ == "__main__":
    main()
