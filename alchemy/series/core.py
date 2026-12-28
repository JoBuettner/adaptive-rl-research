"""One decision per ordinary Alchemy inventory, then deposit every positive stone."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path("scratch/series")
LOW = (1, 2, 4)
HIGH = (6, 5, 3)
ALL = (0, 1, 2)
BANK = 18


@dataclass(frozen=True)
class Round:
    color: int
    targets: tuple
    upgrade: bool = False

    def options(self):
        return tuple(self.color * 3 + i for i in self.targets)

    def stones(self):
        return tuple((HIGH if self.upgrade else LOW)[i] for i in self.targets)


def schedule(seed, k, variant="mixed"):
    """Public manifests are generated independently from the hidden chemistry."""
    if k < 0 or variant not in ("mixed", "wide", "pairs"):
        raise ValueError((k, variant))
    rng = np.random.default_rng(seed)
    rows = []
    for c in rng.integers(6, size=k):
        size = 2 if variant == "pairs" or (variant == "mixed" and rng.integers(2)) else 3
        rows.append(Round(int(c), tuple(map(int, rng.permutation(3)[:size]))))
    for c in rng.permutation(3):
        rows.append(
            Round(2 * int(c) + int(rng.integers(2)), tuple(map(int, rng.permutation(3))), True)
        )
    return tuple(rows)


def canonical(plan):
    """Quotient slot orders, all axis permutations, pair names and pair orientations."""

    def encode(p):
        return bytes(
            6 * sum(1 << p[i] for i in row.targets) + colors[row.color] for row in plan[:-3]
        )

    colors = {}
    for i, r in enumerate(plan[-3:]):
        colors[r.color] = 2 * i
        colors[r.color ^ 1] = 2 * i + 1
    return min(encode(p) for p in permutations(ALL))


@dataclass(frozen=True)
class Catalog:
    rules: np.ndarray
    effects: np.ndarray


@lru_cache(None)
def catalog(prior="chain"):
    """Complete finite laws with uniform prior. Accessible to an evaluator or planner."""
    with np.load("scratch/chem/tables.npz") as db:
        trans = db["trans"][:, :8, :6]
        colors = db["colors"].argsort(1)
        top = (trans[:, 7, ::2] != 7).all(1)
        depth = db["difficulty"]
        allowed = {
            "chain": top & (depth == 3),
            "other": top & (depth < 3),
            "open": depth == 0,
            "all": depth >= 0,
            "top": top,
        }[prior]
    g, m = np.where(np.broadcast_to(allowed[:, None], (len(depth), 48)))
    acts = colors[m][:, :, None]
    before = np.array([LOW, HIGH])[:, None, None, :]
    after = trans[g[None, :, None, None], before, acts[None]]
    # The visible changed coordinate and direction. 0 means no change.
    effects = np.where(after == before, 0, 1 + acts).reshape(2, len(g), 18)
    effects = np.pad(effects, ((0, 0), (0, 0), (0, 1))).astype(np.int8)
    return Catalog(np.column_stack((g, m)), effects)


def increment(up, outcome):
    """Value in addition to just banking. Odd codes lower the stone."""
    if outcome == 0:
        return 0
    if outcome % 2:
        return -int(up)
    return 14 if up else 1


def baseline(row):
    return len(row.targets) if row.upgrade else 0


class Episode:
    """Seed-free public API. Action is a slot index, or -1 to bank immediately."""

    def __init__(self, plan, world, prior="chain"):
        self.plan = tuple(plan)
        self._effects = catalog(prior).effects[:, world, :]
        self.turn = 0

    def step(self, slot):
        if self.turn >= len(self.plan):
            raise RuntimeError("Episode complete")
        r = self.plan[self.turn]
        if not isinstance(slot, (int, np.integer)) or not -1 <= slot < len(r.targets):
            raise ValueError(slot)
        action = BANK if slot == -1 else r.options()[slot]
        outcome = int(self._effects[int(r.upgrade), action])
        self.turn += 1
        return outcome, baseline(r) + increment(r.upgrade, outcome), self.turn == len(self.plan)


def make(seed, k=5, variant="mixed", prior="chain"):
    a, b = np.random.SeedSequence(seed).spawn(2)
    return Episode(
        schedule(a, k, variant), np.random.default_rng(b).integers(len(catalog(prior).rules)), prior
    )
