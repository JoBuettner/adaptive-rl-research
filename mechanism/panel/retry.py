"""One order with physical retries. Exact finite prior over the same tiny panels."""

import csv
import sys
from functools import cache

import numpy as np

from mechanism.panel.exact import Census
from mechanism.types import reset, set_input, trigger


class Retry:
    def __init__(self, census, measure=True):
        self.c = census
        self.measure = measure
        self.best = cache(self._best)

    def try_output(self, b, p, r):
        hits = b & self.c.answers[p]
        future = np.zeros(self.c.horizon + 1, dtype=np.int16)
        if r and b != hits:
            # A failed production damages the latch. Readings are still available
            # before a reset, and the failed configuration can be ruled out.
            future = self.best(b ^ hits, r, True)[p]
        return hits.bit_count() + future[:-1]

    def _best(self, b, r, broken=False):
        v = np.zeros((4, self.c.horizon + 1), np.int16)
        if r:
            v[:, 1:] = self.best(b, r - 1, False)[0, :-1]
        if not broken:
            for p in range(4):
                np.maximum(v[p, 1:], self.try_output(b, p, r), out=v[p, 1:])
        if self.measure:
            for q, mask in enumerate(self.c.yes):
                yes = b & mask
                if yes and yes != b:
                    p = q % 4
                    follow = (
                        self.best(yes, r, broken)[p, :-1]
                        + self.best(b ^ yes, r, broken)[p, :-1]
                    )
                    np.maximum(v[p, 1:], follow, out=v[p, 1:])
        # Two independent writes suffice between non-SET operations.
        for bit in (1, 2):
            np.maximum(v[:, 1:], v[[i ^ bit for i in range(4)], :-1], out=v[:, 1:])
        return v

    def options(self, b, p, r, broken, h):
        if not broken:
            yield trigger(4), self.try_output(b, p, r)[h - 1]
        if self.measure:
            for j in (0, 1):
                yes = b & self.c.yes[4 * j + p]
                yield (
                    trigger(2 + j),
                    sum(self.best(g, r, broken)[p, h - 1] for g in (yes, b ^ yes) if g),
                )
        if r:
            yield reset(5), self.best(b, r - 1, False)[0, h - 1]
        for j in (0, 1):
            q = p ^ (2 >> j)
            yield set_input(j, divmod(q, 2)[j]), self.best(b, r, broken)[q, h - 1]

    def policy(self, o):
        b = self.c.all
        while True:
            s = o.machine.state
            p = 2 * s.bits[0] + s.bits[1]
            r, broken, h = s.resets, s.damaged[-1], s.steps
            a, value = max(self.options(b, p, r, broken, h), key=lambda pair: pair[1])
            assert value == self.best(b, r, broken)[p, h]
            o = yield a
            if a == trigger(4):
                b &= ~self.c.answers[p]
            elif a % 3 == 2:
                yes = b & self.c.yes[4 * (a // 3 - 2) + p]
                b = yes if o.last_reading else b ^ yes


def study():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "mixed",
            "resets",
            "budget",
            "draws",
            "retry_only",
            "adaptive",
            "produce_first",
            "AB_first",
            "BC_first",
            "reset_first",
        ]
    )
    for mixed in (False, True):
        c = Census(mixed)
        retry, active = Retry(c, False), Retry(c)
        b = c.all
        for r in range(4):
            full = active.best(b, r, False)[0]
            direct = retry.best(b, r, False)[0]
            if not r:
                np.testing.assert_array_equal(full, c.value(b, 0))
            assert (full >= direct).all() and (full <= b.bit_count()).all()
            for h in range(3, c.horizon + 1):
                actions = dict(active.options(b, 0, r, False, h))
                assert max(actions.values()) == full[h]
                writer.writerow(
                    [
                        int(mixed),
                        r,
                        h,
                        b.bit_count(),
                        direct[h],
                        full[h],
                        actions[14],
                        actions[8],
                        actions[11],
                        actions.get(15, ""),
                    ]
                )
        active.best.cache_clear()
        retry.best.cache_clear()


if __name__ == "__main__":
    study()
