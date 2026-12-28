"""Train a baseline. Each update uses independent draws from a public-role-aligned bank."""

from time import perf_counter

START = perf_counter()
import argparse
import json
import resource
import tomllib
from pathlib import Path

import jax
import numpy as np

from mechanism.generator import Config
from mechanism.simulator import device
from mechanism.training.checkpoint import load, save
from mechanism.training.data import bank
from mechanism.training.ppo import Settings, initialize, trainer


def train(c, cfg, out, updates, split="iid", resume=None):
    if updates < 1:
        raise ValueError("positive updates required")
    if resume:
        c, cfg, state, key, offset, split = load(resume)
    else:
        state = initialize(cfg, bank(c, 0, 1))
        key = jax.random.PRNGKey(10000 + cfg.seed)
        offset = 0
    pool = bank(c, 10000, 512, split)
    run = trainer(cfg, c.horizon)
    ready = perf_counter()
    logs = []
    steps = resets = 0
    i = 0
    while i < updates:
        count = min(50, updates - i)
        tic = perf_counter()
        state, key, stats = jax.block_until_ready(run(state, key, pool, count))
        elapsed = perf_counter() - tic
        rewards, valid, used = map(np.asarray, stats)
        i += count
        steps += int(valid.sum())
        resets += int(used.sum())
        logs.append(
            {
                "update": offset + i,
                "success": float(rewards.mean()),
                "steps": int(valid.sum()),
                "resets": int(used.sum()),
                "s": elapsed,
            }
        )
    if not all(np.isfinite(np.asarray(p)).all() for p in jax.tree.leaves(state.params)):
        raise ValueError("nonfinite parameters")
    save(out, c, cfg, state, key, offset + updates, split)
    report = {
        "init_s": ready - START,
        "process_s": perf_counter() - START,
        "device": str(pool.horizon.device),
        "updates": updates,
        "worlds": updates * cfg.batch,
        "valid_steps": steps,
        "physical_resets": resets,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "curve": logs,
    }
    (Path(out) / "curve.json").write_text(json.dumps(report, indent=2) + "\n")
    print(out, report["process_s"], steps, logs[0], logs[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/mechanism/tiny.toml"))
    p.add_argument("--device", default="auto")
    p.add_argument("--agent", choices=["mlp", "gru", "entity"], default="gru")
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=500)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--split", choices=["iid", "even"], default="iid")
    a = p.parse_args()
    with jax.default_device(device(a.device)):
        train(
            Config(**tomllib.loads(a.config.read_text())),
            Settings(agent=a.agent, batch=a.num_envs, seed=a.seed),
            a.out,
            a.updates,
            a.split,
            a.resume,
        )
