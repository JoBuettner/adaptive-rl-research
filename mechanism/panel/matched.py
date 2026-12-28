"""Matched experiment planners and interpreters for the six-label path.

Every compound choice is a shortest sequence of physical SETs followed
by one READ or PRODUCE. No state outside History is visible to the actor.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from mechanism.panel.lessons import LIMIT, Q
from mechanism.types import set_input, trigger


class History(NamedTuple):
    layout: jax.Array
    budget: jax.Array
    left: jax.Array
    xy: jax.Array
    seen: jax.Array
    lit: jax.Array


def initial(layout, budget):
    zero = jnp.zeros_like(budget)
    return History(layout, budget, budget, zero, zero, zero)


def cost(xy, point):
    return 1 + jax.lax.population_count(xy ^ point)


def advance(s, action, result):
    active = s.left > 0
    q = action < Q
    bit = jnp.where(active & q, 1 << action, 0)
    xy = jnp.where(active, action % 4, s.xy)
    left = jnp.where(active & q, s.left - cost(s.xy, xy), 0)
    return History(s.layout, s.budget, left, xy, s.seen | bit, s.lit | (bit * result))


def bits(column, width):
    return (column[..., None] >> jnp.arange(width)) & 1


def feasible(s):
    moves = cost(s.xy[..., None], jnp.arange(4))
    answers = moves <= s.left[..., None]
    queries = (bits(s.seen, Q) == 0) & (jnp.tile(moves, (5,)) + 2 <= s.left[..., None])
    return queries, answers


class Policy(nn.Module):
    adaptive: bool

    @nn.compact
    def __call__(self, s):
        seen = bits(s.seen, Q)
        evidence = bits(s.lit, Q) * 2 - seen

        def features(results):
            return jnp.concatenate(
                [
                    2 * bits(s.layout, 5) - 1,
                    jax.nn.one_hot(s.xy, 4),
                    s.budget[..., None] / 24,
                    s.left[..., None] / 24,
                    seen,
                    results,
                ],
                -1,
            )

        def tower(x):
            return nn.tanh(nn.Dense(64)(nn.tanh(nn.Dense(64)(x))))

        # The result-blind planner can reconstruct its next query before
        # any readings arrive. Its interpreter may still stop on evidence.
        planner = tower(
            features(evidence if self.adaptive else jnp.zeros_like(evidence))
        )
        interpreter = tower(features(evidence))
        queries, answers = feasible(s)
        q = nn.Dense(Q)(planner)
        a = nn.Dense(4)(interpreter)
        # Prefer continuing initially so sparse rewards include multistep trials.
        go = nn.Dense(1)(interpreter)[..., 0] + 2.5
        v = nn.Dense(1)(interpreter)[..., 0]
        return (
            jnp.where(queries, q, -1e9),
            jnp.where(answers, a, -1e9),
            jnp.where(queries.any(-1), go, -1e9),
            v,
        )


def choose(outputs, noise=None):
    q, a, go, _ = outputs
    if noise is not None:
        q = q + noise[..., :Q]
        a = a + noise[..., Q : Q + 4]
        go = go + noise[..., -2] - noise[..., -1]
    return jnp.where(go > 0, jnp.argmax(q, -1), Q + jnp.argmax(a, -1)).astype(jnp.int32)


def ideal(s, words):
    """Public prior, conditioned only on measurements. No sampled row index."""
    rows = words[s.layout]
    compatible = ((rows >> 2) & s.seen[:, None]) == s.lit[:, None]
    counts = jnp.stack(
        [jnp.sum(compatible & ((rows & 3) == p), axis=1) for p in range(4)], 1
    )
    return Q + jnp.argmax(jnp.where(feasible(s)[1], counts, -1), axis=1).astype(
        jnp.int32
    )


def rollout(policy, params, s, world, *, noise=None, demo=None, donor=None):
    """The simulator reveals a single bit after each valid query."""

    def tick(state, t):
        if demo is None:
            outputs = policy.apply({"params": params}, state)
            if donor is not None:
                # The planner sees unrelated outcomes only for tests actually run.
                altered = state._replace(lit=state.seen & (donor >> 2))
                query = policy.apply({"params": params}, altered)[0]
                outputs = (query, *outputs[1:])
            action = choose(outputs, None if noise is None else noise[t])
        else:
            action = demo[:, t].astype(jnp.int32)
        action = jnp.where(state.left > 0, action, Q)
        bit = (world >> (2 + action)) & 1
        return advance(state, action, bit), (state, action)

    _, (states, actions) = jax.lax.scan(tick, s, jnp.arange(LIMIT))
    last = (states.left > 0).sum(axis=0) - 1
    idx = (last, jnp.arange(len(last)))
    final = jax.tree.map(lambda x: x[idx], states)
    return states, actions, final, actions[idx]


@partial(jax.jit, static_argnames=("adaptive",))
def greedy(params, adaptive, s):
    return choose(Policy(adaptive).apply({"params": params}, s))


def controller(obs, *, params, adaptive, decoder="learned", script=None):
    """Run a learned policy with ordinary observations in panel.play."""
    from mechanism.panel.lessons import edges, public
    from mechanism.panel.prior import deploy, next_test

    layout = int("".join(str(int(x > y)) for x, y in obs.edges), 2)
    if (
        obs.edges != edges(layout)
        or obs.order != (0, 5)
        or obs.episodes != 1
        or obs.machine.state.resets
    ):
        raise ValueError("use a six-label path without resets")
    if decoder not in ("learned", "ideal"):
        raise ValueError(decoder)
    if decoder == "ideal" or script is not None:
        prior, targets = public(layout)
        b = prior.all
    budget = obs.machine.state.steps
    xy = seen = lit = 0
    while True:
        left = obs.machine.state.steps
        s = History(
            *(np.array([v], np.int32) for v in (layout, budget, left, xy, seen, lit))
        )
        if script is None:
            a = int(greedy(params, adaptive, s)[0])
        else:
            q, script = next_test(b, targets, xy, left, prior, script, "fixed")
            if q is None:
                output = Policy(adaptive).apply({"params": params}, s)
                a = Q + int(jnp.argmax(output[1][0]))
            else:
                a = q
        if a >= Q and decoder == "ideal":
            a = Q - deploy(b, targets, xy, left)[1]
        xy = a % 4
        for axis, v in enumerate(divmod(xy, 2)):
            if obs.machine.state.bits[axis] != v:
                obs = yield set_input(axis, v)
        if a >= Q:
            yield trigger(7)
            return
        obs = yield trigger(2 + a // 4)
        seen |= 1 << a
        lit |= obs.last_reading << a
        if decoder == "ideal" or script is not None:
            yes = b & prior.queries[a]
            b = yes if obs.last_reading else b ^ yes
