"""Accelerated mirror of the scalar specification. One shape per component count."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mechanism.types import Kind, Op


class Layout(NamedTuple):
    kinds: jax.Array
    ports: jax.Array  # -1 for unused
    goal: jax.Array


class DeviceWorld(NamedTuple):
    layout: Layout
    required: jax.Array
    ops: jax.Array
    fragile: jax.Array
    horizon: jax.Array
    resets: jax.Array


class State(NamedTuple):
    bits: jax.Array
    damaged: jax.Array
    steps: jax.Array
    resets: jax.Array
    previous: jax.Array
    terminal: jax.Array


class Observation(NamedTuple):
    layout: Layout
    state: State
    mask: jax.Array


def pack(worlds):
    """Collate validated scalar worlds once on host. Transfer complete batch."""
    rules = [w.rules for w in worlds]

    def columns(f, dtype=np.int32):
        return np.asarray([[f(r) for r in row] for row in rules], dtype=dtype)

    def padded(t):
        return t + (-1,) * (3 - len(t))

    layout = Layout(
        columns(lambda r: r.kind),
        columns(lambda r: padded(r.parents)),
        np.asarray([w.goal for w in worlds], np.int32),
    )
    return jax.device_put(
        DeviceWorld(
            layout,
            columns(lambda r: padded(r.required)),
            columns(lambda r: r.op),
            columns(lambda r: r.lockout, bool),
            np.asarray([w.horizon for w in worlds], np.int32),
            np.asarray([w.resets for w in worlds], np.int32),
        )
    )


def initialize(w):
    return State(
        jnp.zeros_like(w.layout.goal),
        jnp.zeros_like(w.layout.goal, dtype=bool),
        w.horizon,
        w.resets,
        jnp.int32(-1),
        jnp.bool_(False),
    )


def observe(w, s, wiring=True):
    inputs = w.layout.kinds == Kind.INPUT
    mask = jnp.stack((inputs, inputs, ~inputs), axis=1).reshape(-1)
    mask = jnp.append(mask, s.resets > 0) & (s.steps > 0) & ~s.terminal
    layout = (
        w.layout
        if wiring
        else w.layout._replace(ports=jnp.full_like(w.layout.ports, -1))
    )
    return Observation(layout, s, mask)


def step(w, s, a):
    """Masked invalid or post-terminal steps freeze a lane and emit zero reward."""
    a = jnp.asarray(a, dtype=jnp.int32)
    n = s.bits.shape[0]
    i = jnp.clip(a // 3, 0, n - 1)
    k = w.layout.kinds[i]
    reset = a == 3 * n
    assigning = (a % 3) < 2
    valid = jnp.where(
        reset, s.resets > 0, (a >= 0) & (a < 3 * n) & (assigning == (k == Kind.INPUT))
    )
    active = valid & ~s.terminal & (s.steps > 0)
    ports = w.layout.ports[i]
    matches = (s.bits[ports] == w.required[i]) & (ports >= 0)
    ok = jnp.where(
        w.ops[i] == Op.AND,
        (matches | (ports < 0)).all(),
        jnp.where(w.ops[i] == Op.OR, matches.any(), matches.sum() == 1),
    )
    editable = ~s.damaged[i] & ~((k == Kind.LATCH) & (s.bits[i] == 1))
    selected = (jnp.arange(n) == i) & editable
    bits = jnp.where(
        reset,
        0,
        jnp.where(selected, jnp.where(assigning, a % 3, ok.astype(jnp.int32)), s.bits),
    )
    damage = ~reset & (s.damaged | (selected & w.fragile[i] & ~ok))
    goal = w.layout.goal
    won = ((goal < 0) | ((bits == goal) & ~damage)).all()
    proposed = State(
        bits, damage, s.steps - 1, s.resets - reset.astype(jnp.int32), a, won
    )
    new = jax.tree.map(
        lambda after, before: jnp.where(active, after, before), proposed, s
    )
    return (
        new,
        (active & won).astype(jnp.float32),
        new.terminal,
        (new.steps == 0) & ~new.terminal,
    )


init_batch = jax.vmap(initialize)
observe_batch = jax.vmap(observe)
step_batch = jax.vmap(step)


def device(name):
    """Auto prefers an installed accelerator. Explicit requests must succeed."""
    if name not in ("auto", "cpu", "gpu"):
        raise ValueError(name)
    return jax.devices(None if name == "auto" else name)[0]
