"""Finite-deadline audit of the separability of clean and crossed stages.

Pair each X with the Y wired to its binary sensor. Commit to one pair at
a time and budget one output trigger per pair, deferred to the end. Exact
within this serial class only. Counts include all equiprobable latent draws.
"""

import csv
import sys
from collections import Counter
from functools import cache
from itertools import permutations, product

import numpy as np

from mechanism.agents.mixed import POINTS, distance, response
from mechanism.generator import Config, generate, stages
from mechanism.study import play
from mechanism.types import Op, set_input, trigger

UNARY = None
TESTS = (UNARY,) + POINTS
SCRIPTS = tuple(permutations(TESTS))


def shift(values, cost):
    """Charge cost along the budget axis, leaving infeasible entries zero."""
    result = np.zeros_like(values)
    result[cost:] = values[:-cost]
    return result


@cache
def partition(belief, test):
    # A unary read can always be made in place. Its meaning just inverts
    # when X is one. Repeated readings never refine a deterministic history.
    def value(h):
        u, v, op = h
        return u if test is UNARY else int(response(u, (v, op), test))

    return tuple(tuple(h for h in belief if value(h) == b) for b in (0, 1))


class Pair:
    """Conditional plan for one more pair given a suffix value curve."""

    def __init__(self, prior, suffix, adaptive):
        self.prior, self.suffix, self.adaptive = prior, suffix, adaptive
        self.finish = cache(self._finish)
        self.solve = cache(self._solve)
        self.scripts = (None,) if adaptive else SCRIPTS
        self.values = np.maximum.reduce(
            [self.solve(prior, (0, 0), script) for script in self.scripts]
        )

    def guesses(self, belief, xy):
        for target, mass in Counter(h[:2] for h in belief).items():
            # A correct guess leaves the suffix independent of this history.
            yield mass * shift(self.suffix, distance(xy, target) + 1), target

    def _finish(self, belief, xy):
        return np.maximum.reduce([v for v, _ in self.guesses(belief, xy)])

    def tests(self, belief, xy, script):
        for test in TESTS if self.adaptive else script[:1]:
            groups = partition(belief, test)
            if self.adaptive and not all(groups):
                continue
            point = xy if test is UNARY else test
            rest = None if self.adaptive else script[1:]
            total = sum(self.solve(g, point, rest) for g in groups if g)
            yield shift(total, distance(xy, point) + 1), test

    def _solve(self, belief, xy, script):
        stop = self.finish(belief, xy)
        if len({h[:2] for h in belief}) == 1:
            return stop
        return np.maximum.reduce(
            [stop] + [v for v, _ in self.tests(belief, xy, script)]
        )

    def decide(self, budget, belief, xy, script):
        """Decode a stored value at one history. Prefer stopping on ties."""
        best, guess = max(self.guesses(belief, xy), key=lambda pair: pair[0][budget])
        reading = False
        for curve, test in self.tests(belief, xy, script):
            if curve[budget] > best[budget]:
                best, guess, reading = curve, test, True
        return reading, guess


def plans(n, horizon, mixed, adaptive):
    if not 1 <= n <= 12 or horizon < 3 * n:
        raise ValueError("use 1–12 pairs with room for a witness")
    prior = tuple(product(range(2), range(2), Op if mixed else (Op.AND,)))
    suffix = np.ones(horizon + 1, dtype=np.int64)
    for _ in range(n):
        plan = Pair(prior, suffix, adaptive)
        yield plan
        suffix = plan.values


def controller(o, stack):
    """Replay the serial plan through the public interface, without latent data."""
    rows = stages(o)
    if len(stack) != len(rows) or o.state.resets or any(o.state.bits):
        raise ValueError("need a fresh reset-free world matching the plan")
    if len(stack[0].values) <= o.state.steps or 0 in o.goal:
        raise ValueError("unsupported budget or destructive world")
    for index, (x, _, a, b, _) in enumerate(rows):
        y = o.ports[b][1]
        plan = stack[-index - 1]
        belief = plan.prior
        xy = (0, 0)
        # One trigger already reserved for each finalized pair.
        script = max(
            plan.scripts, key=lambda s: plan.solve(belief, xy, s)[o.state.steps - index]
        )
        while True:
            budget = o.state.steps - index
            if budget <= 0 or plan.solve(belief, xy, script)[budget] == 0:
                return
            reading, test = plan.decide(budget, belief, xy, script)
            point = xy if test is UNARY else test
            for site, value in zip((x, y), point):
                if o.state.bits[site] != value:
                    o = yield set_input(site, value)
            if not reading:
                break
            xy = point
            sensor = a if test is UNARY else b
            o = yield trigger(sensor)
            result = o.state.bits[sensor]
            if test is UNARY:
                result = xy[0] if result else 1 - xy[0]
            belief = partition(belief, test)[result]
            if script is not None:
                script = script[1:]
    for *_, output in rows:
        o = yield trigger(output)


def durations(name):
    """One exact 3F cost per latent triple, with the original policy."""
    by_rule = {}
    for seed in range(128):
        inst = generate(Config(1, 11, mixed=True), seed)
        _, code, _, op = inst.signature[0]
        win, steps, *_ = play(inst.world, name)
        assert win and by_rule.setdefault((code, op), steps) == steps
    assert len(by_rule) == 12
    return np.bincount(list(by_rule.values()))


def study():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "mixed",
            "pairs",
            "budget",
            "draws",
            "fixed",
            "adaptive",
            "old_fixed",
            "old_adaptive",
        ]
    )
    costs = [durations("mixed_" + key) for key in ("fixed", "adaptive")]
    for mixed in (False, True):
        old = [np.ones(1, dtype=np.int64)] * 2
        for n, (fixed, adaptive) in enumerate(
            zip(plans(12, 132, mixed, False), plans(12, 132, mixed, True)), 1
        ):
            total = len(fixed.prior) ** n
            old = [np.convolve(x, y) for x, y in zip(old, costs)]
            assert (adaptive.values >= fixed.values).all()
            assert fixed.values[-1] == adaptive.values[-1] == total
            for h in range(3 * n, 11 * n + 1):
                prev = [int(x[: h + 1].sum()) for x in old] if mixed else ["", ""]
                writer.writerow(
                    [
                        int(mixed),
                        n,
                        h,
                        total,
                        fixed.values[h],
                        adaptive.values[h],
                        *prev,
                    ]
                )


if __name__ == "__main__":
    study()
