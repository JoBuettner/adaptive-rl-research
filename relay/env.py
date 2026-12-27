"""Relay dynamics. Only Observation, actions and reward/boundary signals cross to players."""
from random import Random
from typing import NamedTuple

FEES = (1, 4, 5)
SKIP, SOURCE, DEST = range(3)
FLIP, TURN = range(2)
INSPECT, FIRST, SECOND = range(3)


class Order(NamedTuple):
    src: int
    dst: int
    shift: int
    fee: int
    gear: int  # revealed only after the first move
    bounty: int = 8


class World(NamedTuple):
    clocks: tuple[int, ...]  # includes the known depot
    orders: tuple[Order, ...]


class Observation(NamedTuple):
    n: int  # number of non-depot stations
    horizon: int
    episode: int  # zero based
    src: int
    dst: int
    shift: int
    fee: int
    phase: int = INSPECT
    reading: int = -1
    dial: int = 0
    gear: int = 0
    tickets: int = 2
    bounty: int = 8


class Step(NamedTuple):
    obs: Observation | None
    reward: int
    episode_end: bool
    trial_end: bool


def draw(n: int, horizon: int, split: str, key: str, fee=None) -> World:
    """IID conditional on sum parity, with a separate exogenous tape per instance."""
    if n < 2 or horizon < 1 or split not in ('even', 'odd'):
        raise ValueError('need n >= 2, positive horizon and even/odd split')
    rules = Random('rules/' + key)
    tape = Random('tape/' + key)
    clocks = [0] + [rules.randrange(4) for _ in range(n)]
    clocks[-1] ^= (sum(clocks) % 2) ^ int(split == 'odd')
    stakes = Random('stakes/' + key)
    orders = []
    for _ in range(horizon):
        src = tape.randrange(n + 1)
        gap = tape.choice((-1, 1)) if tape.getrandbits(1) else tape.randint(1, n)
        dst = (src + gap) % (n + 1)
        shift = tape.randrange(4) if tape.getrandbits(1) else 0
        price = tape.choice(FEES)
        gear = tape.choice((1, 1, 1, -1))
        orders.append(Order(src, dst, shift, price if fee is None else fee, gear,
                            stakes.choice((4, 4, 8, 16))))
    return World(tuple(clocks), tuple(orders))


def goal(clocks, order):
    return (clocks[order.dst] - clocks[order.src] + order.shift) % 4


def move(dial, action, gear):
    return (-dial if action == FLIP else dial + gear) % 4


def actions(obs):
    if obs.phase == INSPECT:
        return range(3 if obs.tickets else 1)
    return range(2)


class Trial:
    """Scalar state machine. No auto-reset at trial end. A new Trial starts a new world."""

    def __init__(self, world: World):
        if (len(world.clocks) < 2 or world.clocks[0] != 0 or not world.orders
                or any(c not in range(4) for c in world.clocks)):
            raise ValueError('invalid clocks or empty tape')
        for s, d, shift, price, gear, bounty in world.orders:
            if (not 0 <= s < len(world.clocks) or not 0 <= d < len(world.clocks)
                    or s == d or shift not in range(4) or price not in FEES or gear not in (-1, 1)
                    or bounty not in (4, 8, 16)):
                raise ValueError('invalid order')
        self._world = world
        self._tickets = 2
        self.obs = self._start(0)

    def _start(self, i):
        w = self._world
        s, d, shift, price, _, bounty = w.orders[i]
        return Observation(len(w.clocks) - 1, len(w.orders), i, s, d, shift, price,
                           tickets=self._tickets, bounty=bounty)

    def step(self, action: int) -> Step:
        o = self.obs
        if o is None:
            raise RuntimeError('trial over')
        if type(action) is not int or action not in actions(o):
            raise ValueError('invalid action')
        order = self._world.orders[o.episode]
        if o.phase == INSPECT:
            station = (None, o.src, o.dst)[action]
            read = -1 if station is None else self._world.clocks[station]
            self._tickets -= int(bool(action))
            self.obs = o._replace(phase=FIRST, reading=read, tickets=self._tickets)
            return Step(self.obs, -o.fee if action else 0, False, False)
        if o.phase == FIRST:
            self.obs = o._replace(phase=SECOND, dial=move(0, action, 1), gear=order.gear)
            return Step(self.obs, int(action == FLIP), False, False)
        hit = move(o.dial, action, o.gear) == goal(self._world.clocks, o)
        end = o.episode + 1 == o.horizon
        self.obs = None if end else self._start(o.episode + 1)
        return Step(self.obs, o.bounty * hit, True, end)
