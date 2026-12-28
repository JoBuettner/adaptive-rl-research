"""Batched accelerator-compatible mirror of the scalar Panel trial."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mechanism import simulator as hw


class Batch(NamedTuple):
    machines: hw.DeviceWorld
    edges: jax.Array
    orders: jax.Array


class State(NamedTuple):
    episode: jax.Array
    machine: hw.State
    last_action: jax.Array
    last_reading: jax.Array
    last_reward: jax.Array
    done: jax.Array


class Observation(NamedTuple):
    edges: jax.Array
    order: jax.Array
    episode: jax.Array
    episodes: jax.Array
    machine: hw.Observation
    last_action: jax.Array
    last_reading: jax.Array
    last_reward: jax.Array
    done: jax.Array


def pack(trials):
    """Collate trials with the same sensor count and number of orders."""
    b = len(trials)
    if not b or len({(len(t.edges), len(t.orders)) for t in trials}) != 1:
        raise ValueError("use a nonempty uniform-shape batch")
    length = len(trials[0].orders)
    machines = hw.pack([w for t in trials for w in t.worlds])
    machines = jax.tree.map(lambda x: x.reshape((b, length) + x.shape[1:]), machines)
    return jax.device_put(
        Batch(
            machines,
            np.array([t.edges for t in trials], np.int32),
            np.array([t.orders for t in trials], np.int32),
        )
    )


def current(t, index):
    return jax.tree.map(lambda a: a[index], t.machines)


def initialize(t):
    return State(
        jnp.int32(0),
        hw.initialize(current(t, 0)),
        jnp.int32(-1),
        jnp.int32(-1),
        jnp.float32(0),
        jnp.bool_(False),
    )


def observe(t, s):
    o = hw.observe(current(t, s.episode), s.machine)
    return Observation(
        t.edges,
        t.orders[s.episode],
        s.episode,
        jnp.int32(t.orders.shape[0]),
        o._replace(mask=o.mask & ~s.done),
        s.last_action,
        s.last_reading,
        s.last_reward,
        s.done,
    )


def step(t, s, a):
    """As in the hardware backend, invalid and finished lanes are frozen."""
    w = current(t, s.episode)
    machine, reward, success, timeout = hw.step(w, s.machine, a)
    valid = ~s.done & (machine.steps < s.machine.steps)
    end = valid & (success | timeout | (machine.damaged[-1] & (machine.resets == 0)))
    done = end & (s.episode + 1 == t.orders.shape[0])
    rollover = end & ~done
    index = s.episode + rollover.astype(jnp.int32)
    result = jnp.where(
        a % 3 == 2, machine.bits[jnp.clip(a // 3, 0, machine.bits.size - 1)], -1
    )
    if t.orders.shape[0] > 1:
        machine = jax.tree.map(
            lambda fresh, last: jnp.where(rollover, fresh, last),
            hw.initialize(current(t, index)),
            machine,
        )
    proposed = State(index, machine, a, result, reward, done)
    state = jax.tree.map(lambda new, old: jnp.where(valid, new, old), proposed, s)
    return state, jnp.where(valid, reward, 0.0), end, state.done


init_batch = jax.vmap(initialize)
observe_batch = jax.vmap(observe)
step_batch = jax.vmap(step)


def inputs(o, memory):
    """Flat semantic features for the existing MLP and GRU. Public fields only."""
    s = o.machine.state
    mask = o.machine.mask
    b = mask.shape[0]
    start = s.previous == -1
    if memory not in ("carry", "reset", "episode", "erase"):
        raise ValueError(memory)
    forget = (
        (memory == "erase")
        | ((memory == "reset") & (s.previous == mask.shape[-1] - 1))
        | ((memory == "episode") & start)
    )
    # Episode erasure removes even the last transition across that boundary.
    hide = start & (memory == "episode")
    action = jax.nn.one_hot(jnp.where(hide, -1, o.last_action), mask.shape[-1])
    feedback = jnp.stack(
        (jnp.where(hide, -1, o.last_reading), jnp.where(hide, 0, o.last_reward)), 1
    )
    counters = jnp.stack(
        (s.steps / 10, s.resets / 2, o.episode / 10, (o.episodes - o.episode) / 10), 1
    )
    # A connected graph with S edges has at most S+1 labels.
    pairs = jnp.concatenate((o.edges, o.order[:, None, :]), 1)
    graph = jax.nn.one_hot(pairs, o.edges.shape[1] + 1).reshape(b, -1)
    x = jnp.concatenate((s.bits, s.damaged, action, feedback, counters, graph), 1)
    return x[:, None, :], mask, forget
