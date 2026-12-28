"""A single bounded size curriculum. Report all blocks, with no model selection."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import jax

from mechanism.generator import Config
from mechanism.simulator import device
from mechanism.training.data import bank
from mechanism.training.ppo import Settings, initialize, rollout, trainer


def study(out):
    cfg = Settings(agent="entity", seed=20)
    template = initialize(cfg, bank(Config(), 0, 1))
    params = template.params
    key = jax.random.PRNGKey(10000 + cfg.seed)
    sizes = (1, 2, 4, 8)
    batches = {n: bank(Config(n, 5 * n), 40000, 128) for n in sizes}

    def score(state, w, horizon):
        t = rollout(
            state, w, jax.random.key(0), horizon, cfg.width, greedy=True, entity=True
        )
        return t.reward.sum(0), t.valid.sum(0)

    evaluate = jax.jit(score, static_argnums=2)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "curriculum.csv").open("w") as f, (out / "blocks.csv").open("w") as log:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["trained_stages", "tested_stages", "seed", "win", "steps"])
        stats = csv.writer(log, lineterminator="\n")
        stats.writerow(
            ["stages", "updates", "train_steps", "first50", "last50", "train_seconds"]
        )
        for n, updates in ((1, 1000), (2, 1000), (4, 200)):
            start = perf_counter()
            c = Config(n, 5 * n)
            pool = bank(c, 10000, 512)
            state = template.replace(params=params)
            run = trainer(cfg, c.horizon)
            # Fixed chunks keep the time axis of each compiled training loop short.
            total = 0
            for i in range(updates // 50):
                state, key, (curve, steps, _) = jax.block_until_ready(
                    run(state, key, pool, 50)
                )
                if i == 0:
                    first = float(curve.mean())
                total += int(steps.sum())
            params = state.params
            stats.writerow(
                [n, updates, total, first, float(curve.mean()), perf_counter() - start]
            )
            for test in sizes:
                wins, lengths = jax.device_get(evaluate(state, batches[test], 5 * test))
                print(n, test, wins.mean(), flush=True)
                for j, (win, length) in enumerate(zip(wins, lengths)):
                    writer.writerow([n, test, 40000 + j, int(win), int(length)])
            log.flush()
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    with jax.default_device(device(args.device)):
        study(args.out)
