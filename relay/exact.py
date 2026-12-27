"""Exact finite-horizon control for the two-station diagnostic (no sampling)."""
from fractions import Fraction as Q
from functools import cache
from itertools import product

from .env import FEES, move

# Same route and shift on subsequent orders. Fresh gear and fee.
GEARS = ((1, Q(3, 4)), (-1, Q(1, 4)))


@cache
def value(possible, h):
    if not h:
        return Q(0)
    return sum(max(options(possible, h, fee)) for fee in FEES) / len(FEES)


@cache
def route(possible, h):
    def after(dial):
        # A miss rules out only this dial. Even when skipping now, future
        # decisions use all outcomes and may buy information.
        remain = tuple(x for x in possible if x != dial)
        if not remain:
            return 8 + value(possible, h - 1)
        p = Q(dial in possible, len(possible))
        return p * (8 + value((dial,), h - 1)) + (1 - p) * value(remain, h - 1)

    return max(int(first == 0) + sum(
        p * max(after(move(move(0, first, 1), second, gear)) for second in (0, 1))
        for gear, p in GEARS) for first in (0, 1))


def options(possible, h, fee):
    """Optimal values conditional on skip vs reading the sole unknown station."""
    read = sum(route((x,), h) for x in possible) / len(possible) - fee
    return route(possible, h), read


if __name__ == '__main__':
    for possible, h, fee in product(((0, 3), (0, 1, 2, 3)), (1, 2, 3), FEES):
        print(possible, h, fee, *options(possible, h, fee))
