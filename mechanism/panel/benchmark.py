"""Reproducible Panel measurements. Simulator and end-to-end runs are separate."""

import argparse
import json
import resource
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

from mechanism.panel.core import Config

CONFIGS = Path("configs/panel")


def measure(c, batch, steps=1024, repeats=5):
    """Time synchronized legal actions, including hardware and trial restarts."""
    import jax
    import jax.numpy as jnp

    from mechanism.panel import device
    from mechanism.panel.core import generate

    begin = perf_counter()
    trials = [generate(c, i) for i in range(batch)]
    generated = perf_counter()
    worlds = jax.block_until_ready(device.pack(trials))
    packed = perf_counter()

    @jax.jit
    def simulate(bank, key):
        first = device.init_batch(bank)

        def advance(carry, _):
            state, key = carry
            key, draw = jax.random.split(key)
            mask = device.observe_batch(bank, state).machine.mask
            ranks = (jax.random.uniform(draw, (batch,)) * mask.sum(-1)).astype(
                jnp.int32
            )
            actions = (jnp.cumsum(mask, axis=1) <= ranks[:, None]).sum(-1)
            nxt, reward, end, done = device.step_batch(bank, state, actions)
            state = jax.tree.map(
                lambda a, b: jnp.where(done[:, None] if a.ndim == 2 else done, a, b),
                first,
                nxt,
            )
            return (state, key), jnp.stack(
                [
                    end.sum(),
                    done.sum(),
                    (actions == mask.shape[1] - 1).sum(),
                    reward.sum().astype(jnp.int32),
                    mask[jnp.arange(batch), actions].sum(),
                ]
            )

        _, counts = jax.lax.scan(advance, (first, key), None, length=steps)
        return counts.sum(0)

    keys = list(jax.random.split(jax.random.key(42), repeats + 1))
    start = perf_counter()
    jax.block_until_ready(simulate(worlds, keys[0]))
    first_s = perf_counter() - start
    seconds, totals = [], []
    for key in keys[1:]:
        start = perf_counter()
        counts = jax.block_until_ready(simulate(worlds, key))
        seconds.append(perf_counter() - start)
        totals.append(counts.tolist())
    orders, trials, resets, wins, legal = map(sum, zip(*totals))
    assert legal == batch * steps * repeats
    return {
        "batch": batch,
        "labels": c.labels,
        "budget": c.horizon,
        "episodes": c.episodes,
        "retry_limit": c.resets,
        "jax": jax.__version__,
        "device": str(worlds.edges.device),
        "generate_s": generated - begin,
        "pack_s": packed - generated,
        "compile_first_s": first_s,
        "seconds": seconds,
        "steps": legal,
        "steps_per_s": round(legal / sum(seconds)),
        "median_steps_per_s": round(batch * steps / median(seconds)),
        "orders_completed": orders,
        "trials_completed": trials,
        "resets": resets,
        "wins": wins,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def simulator(name, smoke):
    import jax

    from mechanism.simulator import device

    with jax.default_device(device(name)):
        for preset, retries in (("path_6x15", 0), ("transfer", 0), ("transfer", 1)):
            c = Config(**tomllib.loads((CONFIGS / f"{preset}.toml").read_text()))
            for batch in (8,) if smoke else (32, 128, 512):
                stats = measure(
                    replace(c, resets=retries),
                    batch,
                    32 if smoke else 1024,
                    1 if smoke else 5,
                )
                yield {"preset": preset, **stats}


def fits(root, device, smoke):
    """Measure from process creation through exit, including saving traces."""
    for preset, split, count in (
        ("path", "iid", 4000),
        ("path_6x15", "redraw", 4000),
        ("transfer", "redraw", 2000),
        ("transfer", "redraw", 4000),
    ):
        folder = root / f"{preset}-{count}"
        cmd = [
            sys.executable,
            "-m",
            "mechanism.panel.run",
            "--config",
            str(CONFIGS / f"{preset}.toml"),
            "--agent",
            "gru",
            "--batch",
            "128",
            "--seed",
            "101",
            "--split",
            split,
            "--updates",
            str(2 if smoke else count),
            "--out",
            str(folder),
            "--device",
            device,
        ]
        start = perf_counter()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        wall = perf_counter() - start
        r = json.loads((folder / "report.json").read_text())
        yield {
            "preset": preset,
            "seed": 101,
            "agent": "gru",
            "batch": 128,
            "wall_s": wall,
            "steps_per_s": round((r["train_steps"] + r["eval_steps"]) / wall),
            **r,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--fits", type=Path, help="Empty checkpoint root for the full loop")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    runs = (
        fits(args.fits, args.device, args.smoke)
        if args.fits
        else simulator(args.device, args.smoke)
    )
    for row in runs:
        print(json.dumps(row), flush=True)
