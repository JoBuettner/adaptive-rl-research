"""Scalar panel protocol. Agents receive Observation only, never Trial."""

from dataclasses import dataclass, replace
from itertools import combinations
from random import Random

from mechanism.reference import simulator as hardware
from mechanism.types import Kind, Op, Rule, State, World, set_input, trigger
from mechanism.types import Observation as HardwareObservation

Edge = tuple[int, int]


@dataclass(frozen=True)
class Config:
    labels: int = 3
    horizon: int = 8
    episodes: int = 1
    resets: int = 0
    mixed: bool = False
    extra_edges: int = 0
    canonical: bool = False  # fixed path and order for the tiny census
    anchors: int | None = None  # optional known count of hidden AND/OR edges
    topology: str = "tree"

    def __post_init__(self):
        n = self.labels
        if n < 3 or self.horizon < 3 or self.resets < 0 or self.extra_edges < 0:
            raise ValueError("invalid budgets or dimensions")
        if not 1 <= self.episodes <= n * (n - 1) // 2 - self.sensors:
            raise ValueError("need a distinct unmeasured pair for each order")
        if self.anchors is not None and (
            not self.mixed or not 1 <= self.anchors <= self.sensors
        ):
            raise ValueError("specify 1 to S anchors only in mixed mode")
        if self.topology not in ("path", "tree"):
            raise ValueError("unknown topology")
        if self.topology == "path" and (
            self.extra_edges or self.episodes != 1 or self.canonical
        ):
            raise ValueError(
                "directed path uses one endpoint order, no chords or fixed orientation"
            )
        if self.canonical and n != 3:
            raise ValueError("canonical is for the three-label diagnostic")

    @property
    def sensors(self):
        return self.labels - 1 + self.extra_edges


@dataclass(frozen=True)
class Trial:
    """Private. The hardware simulator never needs to know the graph labels."""

    edges: tuple[Edge, ...]
    orders: tuple[Edge, ...]
    settings: tuple[int, ...]
    worlds: tuple[World, ...]
    witnesses: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class PanelState:
    episode: int
    machine: State
    last_action: int = -1
    last_reading: int = -1
    last_reward: int = 0
    done: bool = False


@dataclass(frozen=True)
class Observation:
    edges: tuple[Edge, ...]
    order: Edge
    episode: int
    episodes: int
    machine: HardwareObservation
    last_action: int
    last_reading: int
    last_reward: int
    done: bool


def build(c, edges, orders, settings, ops):
    """Checked construction for exact censuses, generated trials and fixtures."""
    edges, orders = tuple(map(tuple, edges)), tuple(map(tuple, orders))
    settings, ops = tuple(settings), tuple(Op(op) for op in ops)
    if len(settings) != c.labels or any(v not in (0, 1) for v in settings):
        raise ValueError("expected one binary setting per label")
    if len(edges) != c.sensors or len(ops) != c.sensors or len(orders) != c.episodes:
        raise ValueError("unexpected number of edges or orders")
    used = set()
    for i, j in edges + orders:
        pair = tuple(sorted((i, j)))
        if not 0 <= pair[0] < pair[1] < c.labels or pair in used:
            raise ValueError("pairs must be valid and distinct even under reversal")
        used.add(pair)
    connected = {0}
    while True:
        before = len(connected)
        for e in edges:
            if connected.intersection(e):
                connected.update(e)
        if len(connected) == before:
            break
    if len(connected) != c.labels or all(op == Op.XOR for op in ops):
        raise ValueError("need a connected graph and an absolute reference")
    if c.anchors is not None and sum(op != Op.XOR for op in ops) != c.anchors:
        raise ValueError("unexpected number of anchors")
    if not c.mixed and any(op != Op.AND for op in ops):
        raise ValueError("unexpected operation")
    if c.topology == "path" and (
        orders != ((0, c.labels - 1),)
        or any(sorted(e) != [i, i + 1] for i, e in enumerate(edges))
    ):
        raise ValueError("expected an oriented path and its endpoint order")
    if c.canonical and (edges != ((0, 1), (1, 2)) or orders != ((0, 2),)):
        raise ValueError("unexpected canonical layout")

    def wanted(pair):
        return tuple(settings[i] for i in pair)

    base = (Rule(Kind.INPUT),) * 2 + tuple(
        Rule(Kind.GATE, (0, 1), wanted(pair), op) for pair, op in zip(edges, ops)
    )
    worlds, witnesses = [], []
    for pair in orders:
        output = Rule(Kind.LATCH, (0, 1), wanted(pair), lockout=True)
        w = World(base + (output,), (-1,) * len(base) + (1,), c.horizon, c.resets)
        actions = tuple(set_input(j, 1) for j, v in enumerate(wanted(pair)) if v) + (
            trigger(len(base)),
        )
        s = hardware.initialize(w)
        for a in actions:
            s = hardware.step(w, s, a)[0]
        if not s.terminal:
            raise AssertionError("witness did not complete the order")
        worlds.append(w)
        witnesses.append(actions)
    return Trial(edges, orders, settings, tuple(worlds), tuple(witnesses))


def layout(c, seed):
    if c.canonical:
        return ((0, 1), (1, 2)), ((0, 2),)
    rng = Random(f"panel/layout/{seed}")
    if c.topology == "path":
        edges = tuple(
            (j, j + 1) if rng.randrange(2) else (j + 1, j) for j in range(c.labels - 1)
        )
        return edges, ((0, c.labels - 1),)
    labels = list(range(c.labels))
    rng.shuffle(labels)
    tree = {
        tuple(sorted((labels[i], labels[rng.randrange(i)]))) for i in range(1, c.labels)
    }
    unused = [e for e in combinations(range(c.labels), 2) if e not in tree]
    rng.shuffle(unused)
    edges = sorted(tree) + unused[: c.extra_edges]
    rng.shuffle(edges)
    orders = unused[c.extra_edges : c.extra_edges + c.episodes]

    def orient(pairs):
        return tuple(e if rng.randrange(2) else e[::-1] for e in pairs)

    return orient(edges), orient(orders)


def generate(c, seed, split="iid"):
    if split not in ("iid", "even", "odd"):
        raise ValueError("unknown calibration split")
    rng = Random(f"panel/bits/{seed}")
    settings = [rng.randrange(2) for _ in range(c.labels)]
    if split != "iid":
        settings[-1] ^= (sum(settings) % 2) ^ int(split == "odd")
    ops = [Op.AND] * c.sensors
    if c.mixed:
        rng = Random(f"panel/ops/{seed}")
        if c.anchors is None:
            while True:
                ops = [rng.choice(tuple(Op)) for _ in range(c.sensors)]
                if any(op != Op.XOR for op in ops):
                    break
        else:
            ops = [Op.XOR] * c.sensors
            for j in rng.sample(range(c.sensors), c.anchors):
                ops[j] = rng.choice((Op.AND, Op.OR))
    return build(c, *layout(c, seed), settings, ops)


def initialize(trial):
    return PanelState(0, hardware.initialize(trial.worlds[0]))


def observe(trial, s):
    machine = hardware.observe(trial.worlds[s.episode], s.machine)
    if s.done:
        machine = replace(machine, mask=(False,) * len(machine.mask))
    return Observation(
        trial.edges,
        trial.orders[s.episode],
        s.episode,
        len(trial.orders),
        machine,
        s.last_action,
        s.last_reading,
        s.last_reward,
        s.done,
    )


def step(trial, s, action):
    """Return next state, reward, episode boundary, trial done.

    A failed latch with no resets left ends this order. A last-step reading
    survives the change of hardware, including on a timeout.
    """
    if s.done:
        raise ValueError("trial finished")
    index = s.episode
    w = trial.worlds[index]
    m, reward, success, timeout = hardware.step(w, s.machine, action)
    reading = m.bits[action // 3] if action % 3 == 2 else -1
    end = success or timeout or (m.damaged[-1] and m.resets == 0)
    done = end and index + 1 == len(trial.orders)
    if end and not done:
        index += 1
        m = hardware.initialize(trial.worlds[index])
    return PanelState(index, m, action, reading, reward, done), reward, end, done
