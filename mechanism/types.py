"""Public protocol and privileged immutable description. No RNG in transitions."""

from dataclasses import dataclass
from enum import IntEnum


class Kind(IntEnum):
    INPUT = 0
    GATE = 1
    LATCH = 2


class Op(IntEnum):
    AND = 0
    OR = 1
    XOR = 2


@dataclass(frozen=True)
class Rule:
    kind: Kind
    parents: tuple[int, ...] = ()
    required: tuple[int, ...] = ()
    op: Op = Op.AND
    lockout: bool = False

    def __post_init__(self):
        if len(self.parents) != len(self.required) or len(set(self.parents)) != len(
            self.parents
        ):
            raise ValueError("one polarity per distinct port")
        if len(self.parents) > 3 or any(v not in (0, 1) for v in self.required):
            raise ValueError("invalid fan-in or polarity")
        if (self.kind == Kind.INPUT) != (not self.parents):
            raise ValueError("only inputs have no parents")
        if self.op == Op.XOR and len(self.parents) != 2:
            raise ValueError("XOR requires two ports")
        if self.lockout and self.kind != Kind.LATCH:
            raise ValueError("only a latch can lock")


@dataclass(frozen=True)
class World:
    rules: tuple[Rule, ...]
    goal: tuple[int, ...]  # -1 unconstrained. A damaged goal component never qualifies.
    horizon: int
    resets: int

    def __post_init__(self):
        n = len(self.rules)
        if (
            len(self.goal) != n
            or 1 not in self.goal
            or any(v not in (-1, 0, 1) for v in self.goal)
        ):
            raise ValueError("goal must be valid and initially unsatisfied")
        if self.horizon < 1 or self.resets < 0:
            raise ValueError("invalid budget")
        for i, r in enumerate(self.rules):
            if any(j == i or not 0 <= j < n for j in r.parents):
                raise ValueError("invalid port")


@dataclass(frozen=True)
class State:
    bits: tuple[int, ...]
    damaged: tuple[bool, ...]
    steps: int
    resets: int
    previous: int = -1
    terminal: bool = False


@dataclass(frozen=True)
class Observation:
    kinds: tuple[Kind, ...]
    ports: tuple[tuple[int, ...], ...]
    goal: tuple[int, ...]
    state: State
    mask: tuple[bool, ...]

    @property
    def was_reset(self):
        return self.state.previous == len(self.mask) - 1


def set_input(i, value):
    if i < 0 or value not in (0, 1):
        raise ValueError("invalid SET")
    return 3 * i + value


def trigger(i):
    return 3 * i + 2


def reset(n):
    return 3 * n
