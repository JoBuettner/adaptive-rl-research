"""Synchronized transition timing, with legal sampled actions and lane restarts."""

import argparse
import json
import resource
from time import perf_counter

import jax
import jax.numpy as jnp

from mechanism.generator import Config, generate
from mechanism.simulator import device, init_batch, observe_batch, pack, step_batch


def measure(c, batch, steps=512, repeats=3):
    start = perf_counter()
    worlds = [generate(c, i).world for i in range(batch)]
    generated = perf_counter()
    w = jax.block_until_ready(pack(worlds))
    packed = perf_counter()

    @jax.jit
    def run(w, key):
        first = init_batch(w)

        def advance(carry, _):
            s, key = carry
            key, draw = jax.random.split(key)
            mask = observe_batch(w, s).mask
            # One uniform rank per lane among legal actions.
            ranks = (jax.random.uniform(draw, (batch,)) * mask.sum(-1)).astype(
                jnp.int32
            )
            actions = (jnp.cumsum(mask, axis=1) <= ranks[:, None]).sum(-1)
            t, r, done, timeout = step_batch(w, s, actions)
            restart = done | timeout
            state = jax.tree.map(
                lambda a, b: jnp.where(
                    restart[:, None] if a.ndim == 2 else restart, a, b
                ),
                first,
                t,
            )
            return (state, key), (
                restart.sum(),
                r.sum(),
                (actions == mask.shape[1] - 1).sum(),
            )

        _, totals = jax.lax.scan(advance, (first, key), None, length=steps)
        return jax.tree.map(jnp.sum, totals)

    keys = jax.random.split(jax.random.key(42), repeats + 1)
    start_run = perf_counter()
    jax.block_until_ready(run(w, keys[0]))
    ready = perf_counter()
    stats = [jax.block_until_ready(run(w, key)) for key in keys[1:]]
    finish = perf_counter()
    restarts, wins, resets = [int(sum(group)) for group in zip(*stats)]
    total = steps * batch * repeats
    return {
        "stages": c.stages,
        "batch": batch,
        "device": str(w.horizon.device),
        "jax": jax.__version__,
        "generation_s": generated - start,
        "pack_s": packed - generated,
        "compile_first_s": ready - start_run,
        "elapsed_s": finish - ready,
        "steps": total,
        "steps_per_s": round(total / (finish - ready)),
        "restarts": restarts,
        "wins": wins,
        "resets": resets,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--batches", type=int, nargs="+", default=[32, 128, 512])
    p.add_argument("--stages", type=int, nargs="+", default=[2])
    args = p.parse_args()
    with jax.default_device(device(args.device)):
        for n in args.stages:
            for b in args.batches:
                print(json.dumps(measure(Config(n, 6 * n + 1, 1, True), b)), flush=True)
