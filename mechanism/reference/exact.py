"""Tiny uniform finite priors. All three solvers use the same physical transitions."""

from collections import defaultdict
from functools import cache
from itertools import product

from mechanism.generator import Config, generate
from mechanism.reference.simulator import initialize, observe, step


def solve(worlds):
    """Max wins out of len(worlds), not a sampled estimate.

    A node consists of indexed hypotheses and the public states reached in each.
    A blind action is shared across states. An adaptive decision splits by observation.
    """
    initial = tuple((i, initialize(w)) for i, w in enumerate(worlds))
    if len({observe(worlds[i], s) for i, s in initial}) != 1:
        raise ValueError("prior must have identical initial public evidence")

    def options(node):
        i, s = node[0]
        return [a for a, ok in enumerate(observe(worlds[i], s).mask) if ok]

    @cache
    def advance(node, a):
        children = []
        won = 0
        for i, s in node:
            t, r, done, timeout = step(worlds[i], s, a)
            won += r
            if not (done or timeout):
                children.append((i, t))
        return won, tuple(children)

    def partition(node):
        buckets = defaultdict(list)
        for i, s in node:
            buckets[observe(worlds[i], s)].append((i, s))
        return tuple(tuple(b) for b in buckets.values())

    @cache
    def blind(node):
        if not node:
            return 0
        return max(
            won + blind(rest) for won, rest in (advance(node, a) for a in options(node))
        )

    @cache
    def adaptive(node):
        if not node:
            return 0
        return max(action_value(node, a) for a in options(node))

    def action_value(node, a):
        won, rest = advance(node, a)
        return won + sum(adaptive(g) for g in partition(rest))

    @cache
    def frontier(groups):
        """One fixed script, with optional switch to a blind plan at ANY prefix.

        Each coordinate is a history's best win count. The next scripted action
        must be common to all histories still following the script. Keep only
        Pareto-maximal vectors. Stopping can depend on all evidence so far.
        """
        stop = tuple(blind(g) for g in groups)
        if all(n == len(g) for n, g in zip(stop, groups)):
            return (stop,)
        values = {stop}
        for a in options(groups[0]):
            children = []
            spans = []
            for group in groups:
                won, rest = advance(group, a)
                start = len(children)
                children.extend(partition(rest))
                spans.append((won, start, len(children)))
            if children:
                for v in frontier(tuple(children)):
                    values.add(
                        tuple(
                            max(b, won + sum(v[l:r]))
                            for b, (won, l, r) in zip(stop, spans)
                        )
                    )
        return tuple(
            v
            for v in values
            if not any(
                other != v and all(x >= y for x, y in zip(other, v)) for other in values
            )
        )

    result = {
        "worlds": len(initial),
        "blind": blind(initial),
        "fixed": max(map(sum, frontier((initial,)))),
        "adaptive": adaptive(initial),
        "first": {a: action_value(initial, a) for a in options(initial)},
    }
    for f in (frontier, blind, adaptive, advance):
        f.cache_clear()
    return result


def census():
    for destructive, h, nreset in [
        (False, 3, 0),
        (False, 4, 0),
        (False, 5, 0),
        (False, 6, 0),
        (True, 5, 0),
        (True, 5, 1),
        (True, 7, 1),
    ]:
        c = Config(1, h, nreset, destructive, permute=False)
        yield dict(
            destructive=destructive,
            horizon=h,
            resets=nreset,
            **solve(
                [generate(c, 0, codes=k).world for k in product(range(4), repeat=1)]
            ),
        )


if __name__ == "__main__":
    import json

    print(json.dumps(list(census()), indent=2))
