"""On-policy PPO, complete world trajectories, undiscounted Monte Carlo returns."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from mechanism.simulator import init_batch, observe_batch, step_batch
from mechanism.training.networks import ActorCritic, features


@dataclass(frozen=True)
class Settings:
    agent: str = "gru"
    width: int = 32
    batch: int = 128
    epochs: int = 3
    lr: float = 0.003
    entropy: float = 0.01
    seed: int = 0


class Rollout(NamedTuple):
    x: jax.Array
    mask: jax.Array
    action: jax.Array
    logp: jax.Array
    value: jax.Array
    reward: jax.Array
    valid: jax.Array


def initialize(cfg, w):
    o = observe_batch(w, init_batch(w))
    model = ActorCritic(cfg.agent, cfg.width)
    h = jnp.zeros((w.horizon.shape[0], cfg.width))
    params = model.init(
        jax.random.key(cfg.seed), h, features(o, cfg.agent == "entity"), o.mask
    )["params"]
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(cfg.lr, eps=1e-5))
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)


def selected(logits, a):
    return jnp.take_along_axis(jax.nn.log_softmax(logits), a[..., None], -1)[..., 0]


def rollout(
    state, w, key, horizon, width, *, greedy=False, memory="carry", entity=False
):
    """RESET preserves h by default. World start always creates fresh h."""

    def tick(carry, _):
        s, h, key = carry
        key, sample = jax.random.split(key)
        o = observe_batch(w, s)
        x = features(o, entity)
        if memory == "reset":
            h = jnp.where((s.previous == o.mask.shape[-1] - 1)[:, None], 0.0, h)
        elif memory == "erase":
            h = jnp.zeros_like(h)
        elif memory != "carry":
            raise ValueError(memory)
        h, logits, v = state.apply_fn({"params": state.params}, h, x, o.mask)
        a = jnp.argmax(logits, -1) if greedy else jax.random.categorical(sample, logits)
        t, reward, _, _ = step_batch(w, s, a)
        rec = Rollout(x, o.mask, a, selected(logits, a), v, reward, o.mask.any(-1))
        return (t, h, key), rec

    h = jnp.zeros((w.horizon.shape[0], width))
    return jax.lax.scan(tick, (init_batch(w), h, key), None, length=horizon)[1]


def actor_loss(params, state, traj, targets, adv, cfg):
    def forward(h, inputs):
        x, mask = inputs
        h, logits, v = state.apply_fn({"params": params}, h, x, mask)
        return h, (logits, v)

    h = jnp.zeros((traj.action.shape[1], cfg.width))
    _, (logits, v) = jax.lax.scan(forward, h, (traj.x, traj.mask))
    ratio = jnp.exp(selected(logits, traj.action) - traj.logp)
    pg = jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.2) * adv)
    entropy = -(jax.nn.softmax(logits) * jax.nn.log_softmax(logits)).sum(-1)
    loss = -pg + 0.5 * (targets - v) ** 2 - cfg.entropy * entropy
    return (loss * traj.valid).sum() / traj.valid.sum()


def trainer(cfg, horizon):
    """Compile repeated full-batch updates, keeping optimizer state on device."""

    def update(carry, _):
        state, key, pool = carry
        key, pick, sample = jax.random.split(key, 3)
        idx = jax.random.randint(pick, (cfg.batch,), 0, pool.horizon.shape[0])
        w = jax.tree.map(lambda x: x[idx], pool)
        traj = rollout(
            state, w, sample, horizon, cfg.width, entity=cfg.agent == "entity"
        )
        # One terminal reward, so every valid time has the same return.
        targets = traj.reward.sum(0, keepdims=True)
        adv = targets - traj.value
        valid = traj.valid.sum()
        adv = adv - (adv * traj.valid).sum() / valid
        adv = adv / jnp.sqrt((adv**2 * traj.valid).sum() / valid + 1e-6)

        def epoch(_, ts):
            grads = jax.grad(actor_loss)(ts.params, ts, traj, targets, adv, cfg)
            return ts.apply_gradients(grads=grads)

        state = jax.lax.fori_loop(0, cfg.epochs, epoch, state)
        resets = ((traj.action == traj.mask.shape[-1] - 1) & traj.valid).sum()
        return (state, key, pool), (targets.mean(), valid, resets)

    def chunk(state, key, pool, updates):
        (state, key, _), stats = jax.lax.scan(
            update, (state, key, pool), None, length=updates
        )
        return state, key, stats

    return jax.jit(chunk, static_argnums=3)
