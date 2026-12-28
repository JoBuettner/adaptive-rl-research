"""Measure size transfer, structural shift, interaction limits and policy overhead."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import jax
import numpy as np

from mechanism.generator import Config, generate
from mechanism.reference.simulator import initialize, step
from mechanism.simulator import device, pack
from mechanism.study import play
from mechanism.training.checkpoint import load
from mechanism.training.data import canonical
from mechanism.training.ppo import rollout


def run(checkpoint, out, sizes=(1, 2, 4, 8, 12), count=128):
    out.mkdir(parents=True, exist_ok=True)
    _, cfg, state, key, _, _ = load(checkpoint)
    if cfg.agent != "entity":
        raise ValueError("use a shared entity checkpoint")
    timing = []
    with (out / "scale.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["stages", "mixed", "horizon", "seed", "policy", "win", "steps"]
        )
        for n in sizes:

            @jax.jit
            def evaluate(ts, w, horizon=11 * n):
                t = rollout(ts, w, key, horizon, cfg.width, greedy=True, entity=True)
                return t.reward.sum(0), t.valid.sum(0), t.action

            for mixed, h in [(False, 5), (True, 6), (True, 7), (True, 11)]:
                c = Config(n, n * h, mixed=mixed)
                cases = [generate(c, 40000 + i) for i in range(count)]
                ordered = [canonical(case.world) for case in cases]
                w = pack(ordered)
                tic = perf_counter()
                jax.block_until_ready(evaluate(state, w))
                first = perf_counter() - tic
                tic = perf_counter()
                wins, steps, acts = jax.device_get(evaluate(state, w))
                elapsed = perf_counter() - tic
                timing.append(
                    {
                        "stages": n,
                        "mixed": mixed,
                        "horizon": n * h,
                        "first_call": first,
                        "seconds": elapsed,
                        "valid_steps": int(steps.sum()),
                        "padded_slots": 11 * n * count,
                        "layout_signatures": len({i.signature for i in cases}),
                    }
                )
                for i, case in enumerate(cases):
                    prefix = [n, int(mixed), n * h, 40000 + i]
                    s = initialize(ordered[i])
                    for a in acts[: steps[i], i]:
                        s = step(ordered[i], s, int(a))[0]
                    assert s.terminal == wins[i] and (s.terminal or s.steps == 0)
                    writer.writerow([*prefix, "entity", int(wins[i]), steps[i]])
                    agents = ["sweep", "random", "adaptive", "oracle"]
                    agents += ["mixed_fixed", "mixed_adaptive"] if mixed else ["fixed"]
                    for name in agents:
                        win, length, _, _ = play(
                            case.world, name, i + 90000, case.witness
                        )
                        writer.writerow([*prefix, name, win, length])
                f.flush()
                print(n, mixed, h, float(np.mean(wins)), flush=True)
    (out / "scale_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    summarize(out)


def summarize(folder):
    groups = {}
    with (folder / "scale.csv").open() as f:
        for row in csv.DictReader(f):
            key = (int(row["stages"]), int(row["mixed"]), int(row["horizon"]))
            group = groups.setdefault(key, {})
            group.setdefault(row["policy"], {})[int(row["seed"])] = int(row["win"])
    summary = []
    for (n, m, h), policies in groups.items():
        fixed, adaptive = (
            ("mixed_fixed", "mixed_adaptive") if m else ("fixed", "adaptive")
        )
        diffs = [v - policies[fixed][seed] for seed, v in policies[adaptive].items()]
        delta = mean(diffs)
        half = 1.96 * stdev(diffs) / len(diffs) ** 0.5
        summary.append(
            {
                "stages": n,
                "mixed": m,
                "horizon": h,
                "worlds": len(diffs),
                "wins": {p: sum(r.values()) for p, r in policies.items()},
                "delta": delta,
                "normal95": [delta - half, delta + half],
            }
        )
    (folder / "scale.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    with jax.default_device(device(a.device)):
        run(a.checkpoint, a.out)
