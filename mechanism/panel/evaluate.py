"""Small paired public-policy evaluation. No training or accelerator required."""

import argparse
import csv
import tomllib
from functools import partial
from pathlib import Path
from statistics import mean

from mechanism.panel.core import Config, generate
from mechanism.panel.play import play
from mechanism.panel.results import paired
from mechanism.types import reset, trigger


def evaluate(config, seeds, policies, *, split="iid"):
    """Run a new policy generator for each world. Only observations enter it."""
    seen = set()
    for seed in seeds:
        if seed in seen:
            raise ValueError("use distinct trial seeds for paired comparisons")
        seen.add(seed)
        trial = generate(config, seed, split)
        for name, policy in policies.items():
            events = play(trial, policy)
            rewards = [e.reward for e in events if e.boundary]
            if len(rewards) != config.episodes:
                raise ValueError("policy did not complete all orders")
            reads = sum(
                e.action % 3 == 2 and e.action != trigger(config.sensors + 2)
                for e in events
            )
            yield {
                "seed": seed,
                "policy": name,
                "score": sum(rewards),
                "orders": "".join(map(str, rewards)),
                "steps": len(events),
                "readings": reads,
                "resets": sum(e.action == reset(config.sensors + 3) for e in events),
            }


def summary(rows, baseline):
    by_name = {}
    for r in rows:
        scores = by_name.setdefault(r["policy"], {})
        if r["seed"] in scores:
            raise ValueError("duplicate policy and trial")
        scores[r["seed"]] = r
    ref = by_name[baseline]
    for name, table in by_name.items():
        if table.keys() != ref.keys():
            raise ValueError("paired evaluation requires the same seeds")
        scores = list(table.values())
        diff = [int(table[k]["score"]) - int(ref[k]["score"]) for k in ref]
        avg, half = paired(diff, 1.96) if len(diff) > 1 else (diff[0], None)
        yield {
            "policy": name,
            "trials": len(scores),
            **{
                k: mean(int(r[k]) for r in scores)
                for k in ("score", "readings", "steps", "resets")
            },
            "per_order": [
                mean(map(int, col))
                for col in zip(*(r["orders"] for r in scores), strict=True)
            ],
            "difference": avg,
            "half_width": half,
        }


def references(c):
    """Lightweight controls with the public prior and identical deadlines."""
    from mechanism.panel.prior import controller

    if c.resets:
        raise ValueError(
            "these controls require zero retries, or pass your own policies to evaluate"
        )
    names = ["none", "fixed", "skip", "greedy"]
    if c.episodes > 1:
        names.append("fresh")
    return {
        name: partial(
            controller,
            mode="greedy" if name == "fresh" else name,
            memory=name != "fresh",
            anchors=c.anchors,
            mixed=c.mixed,
        )
        for name in names
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/panel/path_6x15.toml"))
    p.add_argument("--trials", type=int, default=128)
    p.add_argument("--start", type=int, default=500000)
    p.add_argument("--split", choices=("iid", "even", "odd"), default="iid")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.trials < 1:
        p.error("use at least one trial")
    config = Config(**tomllib.loads(args.config.read_text()))
    seeds = range(args.start, args.start + args.trials)
    rows = list(evaluate(config, seeds, references(config), split=args.split))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(
        f"{args.config.stem} · {args.trials} {args.split} trials · maximum score {config.episodes}"
    )
    print("Policy   Score   Reads   Steps   Difference from fixed   By order")
    for r in summary(rows, "fixed"):
        margin = "" if r["half_width"] is None else f" ± {r['half_width']:.3f}"
        curve = " ".join(f"{v:.2f}" for v in r["per_order"])
        print(
            f"{r['policy']:7} {r['score']:6.3f} {r['readings']:7.2f} {r['steps']:7.2f}   "
            f"{r['difference']:+.3f}{margin:<14}   {curve}"
        )
