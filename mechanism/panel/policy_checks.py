"""Interventions on frozen Panel checkpoints. The network gets only public inputs."""

from collections import Counter
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mechanism.panel import device
from mechanism.panel.core import Config, build, generate, initialize, observe, step
from mechanism.panel.exact import Census
from mechanism.panel.play import play
from mechanism.panel.pressure import BUDGETS, READS, decision, memory_reference, worlds
from mechanism.panel.prior import mask
from mechanism.panel.readout import replay
from mechanism.panel.run import load
from mechanism.training.networks import ActorCritic
from mechanism.types import set_input


class Rollout(NamedTuple):
    actions: jax.Array
    steps: jax.Array
    scores: jax.Array
    first: jax.Array
    second: jax.Array
    memory: jax.Array
    probabilities: jax.Array


@partial(jax.jit, static_argnames=("agent", "width", "limit"))
def simulate(params, agent, width, bank, limit, prefix, donor):
    """Force an optional prefix. Swap only the incoming state on the first free step."""
    n = bank.edges.shape[0]
    net = ActorCritic(agent, width)
    k = prefix.shape[0]
    forced = jnp.pad(prefix, ((0, limit - k), (0, 0)), constant_values=-1)

    def advance(carry, t):
        s, h = carry
        h = jnp.where(t == k, h[donor], h)
        x, mask, _ = device.inputs(device.observe_batch(bank, s), "carry")
        nxt, logits, _ = net.apply({"params": params}, h, x, mask)
        policy = jnp.argmax(logits, -1)
        a = jnp.where(t < k, forced[t], policy)
        s, r, _, _ = device.step_batch(bank, s, a)
        return (s, nxt), (a, mask.any(1), r, policy, h, logits)

    initial = (device.init_batch(bank), jnp.zeros((n, width)))
    _, (actions, valid, rewards, policy, hidden, logits) = jax.lax.scan(
        advance, initial, jnp.arange(limit)
    )
    return Rollout(
        actions.T,
        valid.sum(0),
        rewards.sum(0),
        policy[0],
        policy[1],
        hidden[k],
        jax.nn.softmax(logits[k]),
    )


@dataclass
class Frozen:
    params: object
    agent: str
    width: int
    split: str

    def run(self, bank, limit, prefix=None, donor=None):
        n = bank.edges.shape[0]
        if prefix is None:
            prefix = np.empty((0, n), np.int32)
        if prefix.shape[0] >= limit or prefix.shape[1] != n:
            raise ValueError("need one prefix per trial with at least one free step")
        if donor is None:
            donor = np.arange(n, dtype=np.int32)
        return jax.device_get(
            simulate(self.params, self.agent, self.width, bank, limit, prefix, donor)
        )

    def __call__(self, trials):
        actions, steps, scores, *_ = self.run(
            device.pack(trials), max(t.worlds[0].horizon for t in trials)
        )
        for t, seq, n, score in zip(trials, actions, steps, scores, strict=True):
            events = play(t, replay(seq[:n].tolist()))
            if len(events) != n or events[-1].reward != score:
                raise AssertionError("checkpoint replay disagrees with scalar hardware")
            yield events


def frozen(suite, folders):
    models = {}
    for folder in folders:
        c, cfg, state, _, _, split = load(folder)
        expected = (
            Config(mixed=True, canonical=True)
            if suite == "tiny"
            else Config(6, mixed=True, anchors=2, topology="path")
        )
        if replace(c, horizon=expected.horizon) != expected:
            raise ValueError(f"{folder} does not match the {suite} suite")
        name = folder.parent.name if folder.name == "carry" else folder.name
        if name in models:
            raise ValueError(f"duplicate checkpoint name {name}")
        models[name] = Frozen(state.params, cfg.agent, cfg.width, split)
    return list(models.items())


def pairs():
    """AB or BC at 00, change either dial, reread the same sensor.

    For each resulting input, find a compatible history with the opposite
    initial reading. The last measurement overwrites the first one.
    """
    trials, forced, labels, budgets, public = [], [], [], [], []
    for h in BUDGETS["tiny"]:
        for sensor in READS:
            for axis in (0, 1):
                prefix = (sensor, set_input(axis, 1), sensor)
                for t in worlds("tiny", h):
                    s = initialize(t)
                    for j, a in enumerate(prefix):
                        s = step(t, s, a)[0]
                        if j == 0:
                            labels.append(s.last_reading)
                    public.append(observe(t, s))
                    trials.append(t)
                    forced.append(prefix)
                    budgets.append(h)
    # A given history fixes h for a deterministic network. One donor per history suffices.
    lookup = {
        (p, o, y): i
        for i, (p, o, y) in enumerate(zip(forced, public, labels, strict=True))
    }
    donor = [
        lookup[p, o, 1 - y] for p, o, y in zip(forced, public, labels, strict=True)
    ]
    # Conditional randomization selects the opposite history with probability
    # P(opposite first reading | same actions, deadline and current display).
    count = Counter(zip(forced, public, labels, strict=True))
    weight = np.array(
        [
            count[p, o, 1 - y] / (count[p, o, 0] + count[p, o, 1])
            for p, o, y in zip(forced, public, labels, strict=True)
        ]
    )
    return (
        trials,
        np.array(forced, np.int32).T,
        np.array(donor, np.int32),
        np.array(labels),
        np.array(budgets),
        np.array(list(lookup.values())),
        weight,
    )


def decode_bit(hidden, labels, budgets, test):
    """Linear ridge probe, trained on the other budgets. One row per public history."""
    x = hidden.astype(float)
    train = budgets != test
    x = x - x[train].mean(axis=0)
    w = np.linalg.solve(
        x[train].T @ x[train] + 1e-3 * np.eye(x.shape[1]),
        x[train].T @ (2 * labels[train] - 1),
    )
    return float(np.mean((x[~train] @ w > 0) == labels[~train]))


def interventions(models):
    trials, prefix, donor, labels, budgets, unique, weight = pairs()
    c = Census(True)
    limits = {h: memory_reference(c, h) for h in BUDGETS["tiny"]}
    bank = device.pack(trials)
    for name, model in models:
        intact = model.run(bank, max(budgets), prefix)
        changed = model.run(bank, max(budgets), prefix, donor)
        shuffled = (1 - weight) * intact.scores + weight * changed.scores
        # Compare the first free decision at exactly the same observation.
        tv = np.abs(intact.probabilities - changed.probabilities).sum(1) / 2
        for h in BUDGETS["tiny"]:
            idx = budgets == h
            ab = idx & (prefix[0] == READS[0])
            first = np.unique(intact.first[ab]).item()
            dark, lit = [
                np.unique(intact.second[ab & (labels == y)]).item() for y in (0, 1)
            ]
            q0, q1 = [decision(c, b, 0, h - 1) for b in (c.all ^ c.yes[0], c.yes[0])]
            yield {
                "policy": name,
                "budget": h,
                "natural": int(first == READS[0]),
                "responds": int(dark != lit),
                "optimal_pair": int(
                    q0[dark] == max(q0.values()) and q1[lit] == max(q1.values())
                ),
                "forced_regret": (
                    max(q0.values()) + max(q1.values()) - q0[dark] - q1[lit]
                )
                / 64,
                "oracle": limits[h][0],
                "oracle_forget": limits[h][1],
                "randomized": float(shuffled[idx].mean()),
                "first": first,
                "dark": dark,
                "lit": lit,
                "histories": int((budgets[unique] == h).sum()),
                "decoded": decode_bit(
                    intact.memory[unique], labels[unique], budgets[unique], h
                ),
                "tv": float(tv[idx].mean()),
                "changed": float(
                    (intact.actions[idx, 3] != changed.actions[idx, 3]).mean()
                ),
                "intact": float(intact.scores[idx].mean()),
                "swapped": float(changed.scores[idx].mean()),
                "intact_mask": hex(mask(intact.scores[idx].astype(bool))),
                "swapped_mask": hex(mask(changed.scores[idx].astype(bool))),
            }


def familiarity(models):
    """Pair the 512 training layouts with independent settings, holding wiring fixed."""
    c = Config(6, 15, mixed=True, anchors=2, topology="path")
    original = worlds("path", 15, 80000, 512)
    for name, model in models:
        if model.split not in ("iid", "redraw", "even"):
            raise ValueError(f"unknown layout bank for {model.split}")
        split = "even" if model.split == "even" else "iid"
        bank = (
            original
            if split == "iid"
            else [generate(c, 80000 + i, split) for i in range(512)]
        )
        fresh, unrelated = [], []
        for i, t in enumerate(bank):
            alt = generate(c, 420000 + i, split)
            ops = [r.op for r in alt.worlds[0].rules[2:-1]]
            other = build(c, t.edges, t.orders, alt.settings, ops)
            fresh.append(other)
            # On the new task, supply original sensor readings but keep its true delivery.
            mixed = replace(
                other.worlds[0],
                rules=t.worlds[0].rules[:-1] + other.worlds[0].rules[-1:],
            )
            unrelated.append(replace(other, worlds=(mixed,)))
        for condition, group in (
            ("original", bank),
            ("fresh", fresh),
            ("unrelated", unrelated),
        ):
            events = list(model(group))
            wins = np.array([e[-1].reward for e in events])
            yield {
                "policy": name,
                "split": model.split,
                "condition": condition,
                "draws": len(group),
                "steps": sum(map(len, events)),
                "wins": int(wins.sum()),
                "mask": hex(mask(wins)),
            }
