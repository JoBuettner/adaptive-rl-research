"""One three-label path. Count wins exactly for every deadline in one pass."""

import csv
import sys
from dataclasses import replace
from functools import cache
from itertools import combinations, permutations, product

import numpy as np

from mechanism.panel.core import Config, build, initialize, layout, step
from mechanism.research.deadline import shift
from mechanism.types import Op, set_input, trigger

TESTS = tuple(range(8))  # 4 * sensor + 2 * x + y


def cases(mixed, horizon=17):
    c = Config(mixed=mixed, canonical=True, horizon=horizon)
    for bits in product(range(2), repeat=3):
        for ops in product(Op if mixed else (Op.AND,), repeat=2):
            if ops != (Op.XOR, Op.XOR):
                yield build(c, *layout(c, 0), bits, ops)


def readings(t):
    for query in TESTS:
        edge, point = divmod(query, 4)
        s = initialize(t)
        for site, value in enumerate(divmod(point, 2)):
            s = step(t, s, set_input(site, value))[0]
        yield step(t, s, trigger(2 + edge))[0].last_reading


def untie(worlds):
    """Misspecified prior. BC has a private copy of B, independent of AB."""
    for t in worlds:
        w = t.worlds[0]
        for b in (0, 1):
            rules = list(w.rules)
            rules[3] = replace(rules[3], required=(b, t.settings[2]))
            yield replace(t, worlds=(replace(w, rules=tuple(rules)),))


class Census:
    def __init__(self, mixed, horizon=17, *, independent=False):
        worlds = list(cases(mixed, horizon))
        if independent:
            worlds = list(untie(worlds))
        self.horizon = horizon
        self.all = (1 << len(worlds)) - 1
        self.yes = tuple(
            sum(v << i for i, v in enumerate(col))
            for col in zip(*map(readings, worlds))
        )
        targets = [2 * t.settings[0] + t.settings[2] for t in worlds]
        self.answers = tuple(
            sum(1 << i for i, t in enumerate(targets) if t == p) for p in range(4)
        )
        self.stop = cache(self._stop)
        self.value = cache(self._value)

    def guesses(self, b, xy):
        for p, mask in enumerate(self.answers):
            score = np.zeros(self.horizon + 1, dtype=np.int16)
            score[1 + (xy ^ p).bit_count() :] = (b & mask).bit_count()
            yield score, p

    def _stop(self, b, xy):
        return np.maximum.reduce([v for v, _ in self.guesses(b, xy)])

    def tests(self, b, xy, script=None):
        for q in TESTS if script is None else range(script[0] * 4, script[0] * 4 + 4):
            yes = b & self.yes[q]
            if script is None and yes in (0, b):
                continue
            p = q % 4
            rest = None if script is None else script[1:]
            total = self.value(yes, p, rest) + self.value(b ^ yes, p, rest)
            yield shift(total, 1 + (p ^ xy).bit_count()), q

    def _value(self, b, xy, script=None):
        if script == (-1,):
            return self.value(b, xy)
        stop = self.stop(b, xy)
        if script == () or stop[-1] == b.bit_count():
            return stop
        return np.maximum.reduce([stop] + [v for v, _ in self.tests(b, xy, script)])

    def fixed_sensor(self):
        """Fix just the sensor sequence. Dials and stopping remain adaptive."""
        best = self.stop(self.all, 0).copy()
        scripts = [() for _ in best]

        def consider(order):
            v = self.value(self.all, 0, order)
            for h in np.flatnonzero(v > best):
                scripts[h] = order
            np.maximum(best, v, out=best)

        # Initialize with balanced orders, then certify against all sequences.
        for first in combinations(range(8), 4):
            consider(tuple(int(i not in first) for i in range(8)))

        def extend(prefix):
            # Relax all further sensor choices. A length-k prefix already
            # covers budgets <= k+1 since at least one production step is due.
            upper = self.value(self.all, 0, prefix + (-1,))
            if (upper <= best).all():
                return
            consider(prefix)
            if (upper > best).any():
                for sensor in (0, 1):
                    extend(prefix + (sensor,))

        extend(())
        return best, scripts

    def policy(self, o, *, script=None, sensors=None):
        """Public decision rule for the canonical diagnostic. Stop on ties."""
        if o.edges != ((0, 1), (1, 2)) or o.order != (0, 2) or o.machine.state.resets:
            raise ValueError("use the canonical zero-reset path")
        if script is not None and sensors is not None:
            raise ValueError("choose one restriction")

        @cache
        def fixed_value(b, xy, order):
            stop = self.stop(b, xy)
            if not order or not b:
                return stop
            return np.maximum(stop, continue_value(b, xy, order))

        def continue_value(b, xy, order):
            q = order[0]
            p = q % 4
            yes = b & self.yes[q]
            total = fixed_value(yes, p, order[1:]) + fixed_value(b ^ yes, p, order[1:])
            return shift(total, 1 + (xy ^ p).bit_count())

        belief = self.all
        while True:
            state = o.machine.state
            h = state.steps
            xy = state.bits[0] * 2 + state.bits[1]
            score, p = max(self.guesses(belief, xy), key=lambda pair: pair[0][h])
            query = None
            if script is not None:
                if script and continue_value(belief, xy, script)[h] > score[h]:
                    query = script[0]
                    script = script[1:]
            elif sensors != ():
                for v, q in self.tests(belief, xy, sensors):
                    if v[h] > score[h]:
                        score, query = v, q
                if sensors is not None:
                    sensors = sensors[1:]
            if query is not None:
                p = query % 4
            for site, value in enumerate(divmod(p, 2)):
                if o.machine.state.bits[site] != value:
                    o = yield set_input(site, value)
            if query is None:
                yield trigger(4)
                return
            o = yield trigger(2 + query // 4)
            yes = belief & self.yes[query]
            belief = yes if o.last_reading else belief ^ yes

    def fixed(self):
        """One ordered list of (sensor,dials) with history-dependent stopping.

        A prefix induces the same posterior partition in every permutation
        of that prefix. Cache the child-row indices for a vectorized backup.
        """

        @cache
        def groups(mask):
            if mask == 0:
                return (self.all,)
            q = mask.bit_length() - 1
            prev = groups(mask ^ (1 << q))
            return tuple(
                part
                for b in prev
                for part in (b & self.yes[q], b & ~self.yes[q])
                if part
            )

        @cache
        def children(mask, q):
            # Two indices per row. -1 refers to an appended empty group.
            index = {b: i for i, b in enumerate(groups(mask | (1 << q)))}
            return tuple(
                np.array([index.get(b & r, -1) for b in groups(mask)])
                for r in (self.yes[q], ~self.yes[q])
            )

        @cache
        def finish(mask, p):
            return np.stack([self.stop(b, p) for b in groups(mask) + (0,)])

        best = self.stop(self.all, 0).copy()
        scripts = [() for _ in best]
        for order in permutations(TESTS):
            mask = 255
            values = finish(mask, order[-1] % 4)
            for i in reversed(TESTS):
                q = order[i]
                mask ^= 1 << q
                xy = order[i - 1] % 4 if i else 0
                a, b = children(mask, q)
                cost = 1 + (xy ^ (q % 4)).bit_count()
                v = finish(mask, xy).copy()
                v[:-1, cost:] = np.maximum(
                    v[:-1, cost:], values[a, :-cost] + values[b, :-cost]
                )
                values = v
            for h in np.flatnonzero(values[0] > best):
                scripts[h] = order
            np.maximum(best, values[0], out=best)
        return best, scripts

    def first(self, belief=None, *, xy=0):
        """Force one physical action, then let an adaptive policy take over."""
        root = self.all if belief is None else belief
        if xy not in range(4):
            raise ValueError("invalid dial position")
        x, y = divmod(xy, 2)
        follow = [self.value(root, p) for p in (y, 2 + y, 2 * x, 2 * x + 1)]
        for q in (xy, 4 + xy):
            yes = self.yes[q] & root
            follow.append(self.value(yes, xy) + self.value(root ^ yes, xy))
        result = [shift(v, 1) for v in follow]
        production = np.zeros_like(result[0])
        production[1:] = (root & self.answers[xy]).bit_count()
        return [*result, production]


def study():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "mixed",
            "budget",
            "draws",
            "blind",
            "fixed",
            "sensor_order",
            "adaptive",
            "script",
            "sensors",
            "x0",
            "x1",
            "y0",
            "y1",
            "AB",
            "BC",
            "produce",
        ]
    )
    for mixed in (False, True):
        c = Census(mixed)
        fixed, scripts = c.fixed()
        sensor, orders = c.fixed_sensor()
        free = c.value(c.all, 0)
        blind = c.stop(c.all, 0)
        first = c.first()
        assert (
            (blind <= fixed).all()
            and (fixed <= sensor).all()
            and (sensor <= free).all()
        )
        np.testing.assert_array_equal(free, np.maximum.reduce(first))
        for h in range(3, c.horizon + 1):
            writer.writerow(
                [
                    int(mixed),
                    h,
                    c.all.bit_count(),
                    blind[h],
                    fixed[h],
                    sensor[h],
                    free[h],
                    "".join(map(str, scripts[h])),
                    "".join(map(str, orders[h])),
                    *(v[h] for v in first),
                ]
            )


if __name__ == "__main__":
    study()
