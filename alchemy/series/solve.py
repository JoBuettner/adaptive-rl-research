"""Exact policy comparisons on public manifests. Integer returns summed over worlds."""

from functools import lru_cache
from itertools import product

from .core import BANK, baseline, increment


class Solver:
    def __init__(self, cat):
        self.cat = cat
        self.n = len(cat.rules)
        self.full = (1 << self.n) - 1
        self.masks = []
        for up, table in enumerate(cat.effects):
            stage = []
            for col in table.T:
                stage.append(
                    tuple(
                        (sum(1 << int(i) for i in (col == v).nonzero()[0]), increment(up, v), v)
                        for v in range(7)
                        if (col == v).any()
                    )
                )
            self.masks.append(stage)

    def game(self, plan):
        return Game(self, plan)


class Game:
    def __init__(self, solver, plan):
        self.s = solver
        self.plan = plan
        self.k = len(plan) - 3
        self.menu = [r.options() for r in plan]
        assert all(r.upgrade == (i >= self.k) for i, r in enumerate(plan))
        # Skip during early rounds is dominated. A negative stone cannot lose
        # bankable value. Observations can be ignored and vials expire.
        self.menu = [m if i < self.k else (BANK,) + m for i, m in enumerate(self.menu)]
        self.split = lru_cache(None)(self._split)
        self.opt = lru_cache(None)(self._opt)
        self.tape = lru_cache(None)(self._tape)
        self.fixed = lru_cache(None)(self._fixed)
        self.revise = lru_cache(None)(self._revise)
        self.cheap = lru_cache(None)(self._cheap)
        self.myopic = lru_cache(None)(self._myopic)

    def _split(self, up, b, a):
        return tuple(
            (s, inc * s.bit_count(), v) for mask, inc, v in self.s.masks[up][a] if (s := b & mask)
        )

    def children(self, t, b, a):
        return self.split(t >= self.k, b, a)

    def _opt(self, t, b, delayed=False):
        if t == len(self.plan):
            return 0, BANK

        # No information has value beyond the last trial.
        def val(a):
            if t == len(self.plan) - 1:
                return sum(inc for _, inc, _ in self.children(t, b, a))
            return sum(
                (0 if delayed and t < self.k else inc) + self.opt(t + 1, s, delayed)[0]
                for s, inc, _ in self.children(t, b, a)
            )

        return max(((val(a), a) for a in self.menu[t]), key=lambda x: x[0])

    def _tape(self, b, tape):
        # Both objectives share the exact same optimal late allocation.
        if not tape:
            v = self.opt(self.k, b)[0]
            return v, v
        total = late = 0
        for s, inc, _ in self.split(False, b, tape[0]):
            v, d = self.tape(s, tape[1:])
            total += v + inc
            late += d
        return total, late

    def _fixed(self, t, b):
        # Could stop probing, but cannot obtain a positive benefit from doing so.
        best = late = -1
        chosen = None
        for tape in product(*self.menu[t : self.k]):
            v, d = self.tape(b, tape)
            if v > best:
                best, chosen = v, tape
            late = max(late, d)
        return best, late, chosen

    def _revise(self, b, tape):
        # Start with a fixed suffix. Either replace it once now using all
        # evidence, or act and keep the right to replace it at a later boundary.
        if len(tape) <= 1:
            return self.fixed(self.k - len(tape), b)[:2]
        total = late = 0
        for s, inc, _ in self.split(False, b, tape[0]):
            v, d = self.revise(s, tape[1:])
            total += v + inc
            late += d
        replace = self.fixed(self.k - len(tape), b)
        return max(total, replace[0]), max(late, replace[1])

    def _cheap(self, t, b, rule):
        if t == self.k:
            return self.opt(t, b)[0], self.opt(t, b)[0], BANK

        def quality(a):
            parts = self.children(t, b, a)
            # Gini impurity reduction of the posterior, up to affine transformation.
            information = -sum(s.bit_count() ** 2 for s, _, _ in parts)
            immediate = sum(inc for _, inc, _ in parts)
            if rule == "greedy":
                return immediate, information
            if rule == "split":
                return information, immediate
            return sum(self.opt(t + 1, s)[0] + inc for s, inc, _ in parts), 0

        a = self.opt(t, b)[1] if rule == "optimal" else max(self.menu[t], key=quality)
        total = late = 0
        for s, inc, _ in self.children(t, b, a):
            v, d, _ = self.cheap(t + 1, s, rule)
            total += v + inc
            late += d
        return total, late, a

    def _myopic(self, t, b):
        if t == self.k:
            return self.opt(t, b)[0]
        scores = []
        for a in self.menu[t]:
            parts = self.children(t, b, a)
            now = sum(inc for _, inc, _ in parts)
            scores.append((now, now + sum(self.myopic(t + 1, s) for s, _, _ in parts)))
        return max(scores)[1]

    def witness(self, t, b):
        if t == self.k:
            return None
        best, a = self.opt(t, b)

        def evaluate(act):
            parts = self.children(t, b, act)
            now = sum(inc for _, inc, _ in parts)
            return now, now + sum(self.opt(t + 1, s)[0] for s, _, _ in parts)

        now, _ = evaluate(a)
        greedy, other = max(evaluate(x) for x in self.menu[t])
        if now < greedy and best > other:
            return (t, b, a)
        for s, _, _ in self.children(t, b, a):
            found = self.witness(t + 1, s)
            if found:
                return found
        return None

    def summary(self):
        b = self.s.full
        fixed, late, _ = self.fixed(0, b)
        single, slate = fixed, late
        if self.k > 1:
            # First action is common. An immediate unconditional revision
            # is already included by maximizing over initial tapes.
            for tape in product(*self.menu[: self.k]):
                v, d = self.revise(b, tape)
                single, slate = max(single, v), max(slate, d)
        adaptive, delayed, _ = self.cheap(0, b, "optimal")
        assert adaptive == self.opt(0, b)[0]
        passive = self.opt(self.k, b)[0]
        assert passive <= fixed <= single <= adaptive
        assert passive <= late <= slate
        myopic = self.myopic(0, b)
        assert myopic <= adaptive
        oracle = sum(
            max(
                increment(t >= self.k, int(self.s.cat.effects[int(t >= self.k), w, a]))
                for a in menu
            )
            for t, menu in enumerate(self.menu)
            for w in range(self.s.n)
        )
        assert adaptive <= oracle
        out = {
            "n": self.s.n,
            "oracle": oracle,
            "myopic": myopic,
            "sacrifice": int(self.witness(0, b) is not None),
            "base": sum(map(baseline, self.plan)),
            "passive": passive,
            "fixed": fixed,
            "revision": single,
            "adaptive": adaptive,
            "late": delayed,
            "late_fixed": late,
            "late_revision": slate,
        }
        for rule in ("greedy", "split"):
            v, d, _ = self.cheap(0, b, rule)
            out[rule] = v
            out[rule + "_late"] = d
        return out
