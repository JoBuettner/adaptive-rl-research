"""3E. Five independent PPO initializations per condition, complete latent census."""

import argparse
import csv
import resource
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from mechanism.evaluate import census
from mechanism.generator import Config
from mechanism.simulator import device, pack
from mechanism.training.data import bank, canonical
from mechanism.training.ppo import Settings, initialize, rollout, trainer

TASKS = {
    "tiny": Config(),
    "recovery": Config(1, 7, 1, True),
    "transfer": Config(2, 10, 0),
}


def conditions(c):
    return {
        "base": c,
        "short": replace(c, horizon=c.horizon - 2),
        "long": replace(c, horizon=c.horizon + 3),
        "resets": replace(c, resets=1 - c.resets),
    }


def study(out, smoke=False):
    out.mkdir(parents=True, exist_ok=True)
    with (
        (out / "adaptation.csv").open("w") as f,
        (out / "runs.csv").open("w") as timing,
    ):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["task", "agent", "seed", "condition", "memory", "code", "win", "actions"]
        )
        stats = csv.writer(timing, lineterminator="\n")
        stats.writerow(
            [
                "task",
                "agent",
                "seed",
                "updates",
                "steps",
                "resets",
                "first50",
                "last50",
                "seconds",
                "peak_kib",
            ]
        )
        for task, c in TASKS.items():
            split = "even" if task == "transfer" else "iid"
            pool = bank(c, 10000, 512, split)
            cases = [
                (condition, i)
                for condition, spec in conditions(c).items()
                for i in census(spec)
            ]
            w = pack([canonical(i.world) for _, i in cases])
            for agent in ("gru",) if task == "transfer" else ("mlp", "gru"):
                cfg = Settings(agent=agent)
                template = initialize(cfg, bank(c, 0, 1))
                modes = ("carry",) if agent == "mlp" else ("carry", "reset", "erase")
                run = trainer(cfg, c.horizon)
                evaluate = jax.jit(
                    lambda state, w, h=c.horizon + 3, width=cfg.width, modes=modes: (
                        tuple(
                            rollout(
                                state,
                                w,
                                jax.random.key(0),
                                h,
                                width,
                                greedy=True,
                                memory=m,
                            )
                            for m in modes
                        )
                    )
                )
                for seed in range(11, 12 if smoke else 16):
                    tic = perf_counter()
                    # Keep static optimizer and module functions identical between traces.
                    fresh = initialize(replace(cfg, seed=seed), bank(c, 0, 1))
                    state = template.replace(params=fresh.params)
                    key = jax.random.PRNGKey(10000 + seed)
                    updates = 2 if smoke else 1000
                    state, key, (curve, steps, used) = run(state, key, pool, updates)
                    results = jax.device_get(evaluate(state, w))
                    elapsed = perf_counter() - tic
                    if not all(np.isfinite(v.logp).all() for v in results):
                        raise ArithmeticError("nonfinite logits")
                    stats.writerow(
                        [
                            task,
                            agent,
                            seed,
                            updates,
                            int(steps.sum()),
                            int(used.sum()),
                            float(curve[:50].mean()),
                            float(curve[-50:].mean()),
                            elapsed,
                            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        ]
                    )
                    for mode, t in zip(modes, results):
                        for j, (cond, i) in enumerate(cases):
                            actions = t.action[:, j][t.valid[:, j]]
                            writer.writerow(
                                [
                                    task,
                                    agent,
                                    seed,
                                    cond,
                                    mode,
                                    "".join(str(k) for _, k in i.signature),
                                    int(t.reward[:, j].sum()),
                                    " ".join(map(str, actions)),
                                ]
                            )
                    f.flush()
                    timing.flush()
                    print(task, agent, seed, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    with jax.default_device(device(args.device)):
        study(args.out, args.smoke)
