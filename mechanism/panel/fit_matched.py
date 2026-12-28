"""Fit matched planners with terminal reward or public demonstrations."""

import argparse
import json
import resource
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

from mechanism.panel.lessons import BUDGETS, LIMIT, Q, partition, tables
from mechanism.panel.matched import Policy, cost, ideal, initial, rollout

ARMS = (
    "fixed",
    "adaptive",
    "fixed_ideal",
    "adaptive_ideal",
    "decoder",
    "fixed_clone",
    "adaptive_clone",
)
SEEDS = (501, 502, 503, 504)


def log_probs(outputs, actions, arm):
    q, a, go, v = outputs

    def categorical(x, k):
        lp = jax.nn.log_softmax(x)
        return jnp.take_along_axis(lp, k[..., None], -1)[..., 0], -(
            lp * jnp.exp(lp)
        ).sum(-1)

    query = actions < Q
    pq, eq = categorical(q, jnp.minimum(actions, Q - 1))
    pa, ea = categorical(a, jnp.maximum(0, actions - Q))
    if arm == "decoder":
        return pa, ea, v
    if arm.endswith("ideal"):
        pa = ea = 0.0
    pg, ps = jax.nn.log_sigmoid(go), jax.nn.log_sigmoid(-go)
    lp = jnp.where(query, pg + pq, ps + pa)
    ent = jax.nn.sigmoid(go) * (eq - pg) + jax.nn.sigmoid(-go) * (ea - ps)
    return lp, ent, v


def create(arm, seed):
    policy = Policy(arm.startswith("adaptive"))
    params = policy.init(
        jax.random.key(seed), initial(jnp.array([0]), jnp.array([15]))
    )["params"]
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(0.003, eps=1e-5))
    return TrainState.create(apply_fn=policy.apply, params=params, tx=tx)


@partial(jax.jit, static_argnames=("arm", "batch", "updates"))
def train(state, key, words, demos, train_ids, *, arm, batch, updates):
    policy = Policy(arm.startswith("adaptive"))
    cloning = arm.endswith("clone")
    decoder = arm == "decoder"

    def update(carry, _):
        state, key = carry
        key, k1, k2, k3, k4 = jax.random.split(key, 5)
        i = jax.random.randint(k1, (batch,), 0, 32)
        j = train_ids[jax.random.randint(k2, (batch,), 0, len(train_ids))]
        k = jax.random.randint(k3, (batch,), 0, len(BUDGETS))
        world = words[i, j]
        start = initial(i, jnp.array(BUDGETS)[k])
        demo = demos[k, i, j] if cloning or decoder else None
        noise = (
            None if cloning or decoder else jax.random.gumbel(k4, (LIMIT, batch, Q + 6))
        )
        s, actions, final, answer = rollout(
            policy, state.params, start, world, noise=noise, demo=demo
        )

        def predict(params):
            return policy.apply({"params": params}, s)

        valid = s.left > 0
        if decoder:
            s = final
            logits = predict(state.params)[1]
            answer = actions = Q + jax.random.categorical(k4, logits)
            valid = s.left > 0
        if arm.endswith("ideal"):
            answer = ideal(final, words)
        reward = ((world & 3) == answer - Q).astype(jnp.float32)
        steps = start.budget - final.left + cost(final.xy, answer % 4)
        weight = valid / jnp.maximum(1, valid.sum())
        old, _, v = log_probs(predict(state.params), actions, arm)
        adv = reward - v
        adv = adv - (adv * weight).sum()
        adv = adv / jnp.sqrt((adv**2 * weight).sum() + 1e-6)

        def loss(params):
            lp, entropy, values = log_probs(predict(params), actions, arm)
            if cloning:
                return -(lp * weight).sum()
            ratio = jnp.exp(lp - old)
            obj = jnp.minimum(adv * ratio, adv * jnp.clip(ratio, 0.8, 1.2))
            return (
                (0.5 * (values - reward) ** 2 - obj - 0.01 * entropy) * weight
            ).sum()

        def epoch(_, ts):
            grads = jax.grad(loss)(ts.params)
            return ts.apply_gradients(grads=grads)

        fit = jax.lax.fori_loop(0, 1 if cloning else 2, epoch, state)
        return (fit, key), (steps.sum(), reward.sum(), loss(state.params))

    return jax.lax.scan(update, (state, key), None, length=updates)


def fit(arm, seed, dest, words, demos, *, updates=2000, batch=128):
    if arm not in ARMS or updates < 1 or batch < 1:
        raise ValueError("invalid arm, updates or batch")
    start = perf_counter()
    folder = dest / f"{arm}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    state = create(arm, seed)
    key = jax.random.key(100000 + seed)
    data = (
        demos[int(arm.startswith("adaptive"))]
        if arm == "decoder" or arm.endswith("clone")
        else None
    )
    ids = partition()[0].astype(np.int32)
    curve = []
    for offset in range(0, updates, 250):
        tick = perf_counter()
        size = min(250, updates - offset)
        (state, key), (steps, hits, loss) = jax.block_until_ready(
            train(state, key, words, data, ids, arm=arm, batch=batch, updates=size)
        )
        if not np.isfinite(loss).all():
            raise ArithmeticError("nonfinite loss")
        curve.append(
            {
                "updates": offset + size,
                "steps": int(steps.sum()),
                "wins": int(hits.sum()),
                "loss": float(loss.mean()),
                "seconds": round(perf_counter() - tick, 4),
            }
        )
        print(arm, seed, curve[-1], flush=True)
    metadata = {
        "arm": arm,
        "seed": seed,
        "batch": batch,
        "updates": updates,
        "curve": curve,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "seconds": round(perf_counter() - start, 4),
    }
    (folder / "params.msgpack").write_bytes(serialization.to_bytes(state.params))
    (folder / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load(folder):
    meta = json.loads((folder / "settings.json").read_text())
    params = serialization.from_bytes(
        create(meta["arm"], meta["seed"]).params,
        (folder / "params.msgpack").read_bytes(),
    )
    return meta, params


def actor(folder):
    """Restore the complete evaluation policy, including any supplied module."""
    from mechanism.panel.lessons import DATA
    from mechanism.panel.matched import controller
    from mechanism.panel.results import read

    meta, params = load(folder)
    arm = meta["arm"]
    scripts = {}
    if arm == "decoder":
        for row in read(DATA / "frontier/bounds.csv"):
            scripts[row["orientation"], int(row["budget"])] = tuple(
                map(int, row["script"].split())
            )

    def policy(obs):
        stem = "".join(str(int(x > y)) for x, y in obs.edges)
        script = scripts[stem, obs.machine.state.steps] if scripts else None
        return controller(
            obs,
            params=params,
            adaptive=arm.startswith("adaptive"),
            decoder="ideal" if arm.endswith("ideal") else "learned",
            script=script,
        )

    return policy


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--demos", type=Path)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args()
    if any(a.endswith("clone") or a == "decoder" for a in args.arms) and not args.demos:
        p.error("provide --demos for supplied experiments or imitation")
    with jax.default_device(jax.devices("cpu")[0]):
        words = tables().astype(np.int32)
        demos = np.load(args.demos)["actions"] if args.demos else None
        for arm in args.arms:
            for seed in args.seeds:
                fit(
                    arm,
                    seed,
                    args.out,
                    words,
                    demos,
                    updates=args.updates,
                    batch=args.batch,
                )
