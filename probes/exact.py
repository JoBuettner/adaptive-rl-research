"""Finite decision problems, solved without sampling or a learned policy."""
from collections import defaultdict
from functools import cache
from fractions import Fraction
from itertools import combinations, permutations
import json
from typing import NamedTuple


def partition(worlds, outcome):
    buckets = defaultdict(list)
    for world in worlds:
        buckets[outcome(world)].append(world)
    return tuple(tuple(v) for v in buckets.values())


def census(worlds, tests, observe, payoff, budget):
    """Count wins with optimal decisions at every leaf of a uniform prior."""
    def committed(schedule):
        groups = partition(worlds, lambda w: tuple(observe(w, q) for q in schedule))
        return sum(map(payoff, groups))

    @cache
    def adaptive(group, left):
        if not left or len(group) == 1:
            return payoff(group)
        return max(sum(adaptive(g, left - 1) for g in
                       partition(group, lambda w: observe(w, q))) for q in tests)

    # Repeats and order carry no extra information for fixed, noiseless probes.
    scores = [committed(s) for s in combinations(tests, budget)]
    return dict(fixed=max(scores), adaptive=adaptive(worlds, budget),
                random_fixed=str(Fraction(sum(scores), len(scores))))


PAIRS = tuple(map("".join, permutations("ABC", 2)))
LOCKS = tuple((lever, pos) for lever in "ABC" for pos in (0, 1))


def opens(world, pair):
    lever, pos = world
    return pair[pos] == lever


def locks():
    # The two solutions together uniquely determine the mechanism.
    def open_one(group):
        return max(sum(opens(w, pair) for w in group) for pair in PAIRS)

    return {name: [census(LOCKS, PAIRS, opens, payoff, k) for k in range(5)]
            for name, payoff in (("one", open_one), ("both", lambda g: 1))}


def affected(root, site, end):
    """A pulse propagates along all outgoing edges of a path rooted at root."""
    if site < root:
        return range(site + 1)
    if site > root:
        return range(site, end + 1)
    return range(end + 1)


def operate(root, dark, writes):
    """Simulate raw writes. Return the final set of lit sites to the evaluator."""
    lit = set()
    for site, bit in writes:
        region = affected(root, site, len(dark) - 1)
        if bit == dark[site]:
            lit.difference_update(region)
        else:
            lit.update(region)
    return lit


def commands(guess, cut, dark):
    return ((guess, 1 - dark[guess]), (cut, dark[cut]))


def reading(root, site):
    """Sufficient statistic of the public pulse footprint on an interior site."""
    return (root > site) - (root < site)


def path_counts(n, k):
    roots = tuple(range(1, n + 1))
    return census(roots, roots, reading, lambda g: 1, k)


UNIT = 60  # exact integer accounting. Each deployment costs one tick.


class Value(NamedTuple):
    ticks: int       # sum over possible roots
    probes: int      # sum over possible roots
    action: str
    site: int


def optimize(n, horizon, budget, price, mode):
    """Optimal online policy on a calibrated path, uniform prior.

    A menu preselects up to budget sites. Even their order, timing, stopping,
    and deployment guesses can depend on all intervening public outcomes.
    """
    if not (1 <= n < UNIT and 0 <= budget <= n and horizon > 0 and price >= 0):
        raise ValueError("outside supported range")
    roots = tuple(range(1, n + 1))

    @cache
    def solve(group, h, k, sites):
        m = len(group)
        if not h:
            return Value(0, 0, "end", 0)
        if m == 1:
            return Value(h * (UNIT - 1), 0, "write", group[0])

        def choices():
            # Guessing dominates skipping because 1/m exceeds the write fee.
            # On success the remaining h-1 goals are solved with certainty.
            for guess in group:
                rest = tuple(r for r in group if r != guess)
                fail = solve(rest, h - 1, k, sites)
                yield Value(UNIT - m + (h - 1) * (UNIT - 1) + fail.ticks,
                            fail.probes, "write", guess)
            if k:
                for q in sites:
                    groups = partition(group, lambda r: reading(r, q))
                    if len(groups) == 1:
                        continue
                    children = [solve(g, h, k - 1, sites) for g in groups]
                    yield Value(sum(c.ticks for c in children) - m * price,
                                m + sum(c.probes for c in children), "probe", q)

        return max(choices(), key=lambda v: (v.ticks, -v.probes))

    if mode == "menu":
        menus = combinations(roots, budget)
    elif mode == "adaptive":
        menus = [roots]
    elif mode == "passive":
        menus = [()]
    else:
        raise ValueError(mode)
    value, selected = max(((solve(roots, horizon, budget, sites), sites) for sites in menus),
                          key=lambda x: (x[0].ticks, -x[0].probes))
    # Replay the resulting public decision tree on the actual simulator.
    traces = {}
    total = used = 0
    end = n + horizon
    dark = tuple(int(i % 3 == 1) for i in range(end + 1))  # value invariant to calibration
    for root in roots:
        h, k, group = horizon, budget, roots
        steps = []
        while h:
            choice = solve(group, h, k, selected)
            q = choice.site
            if choice.action == "probe":
                seen = affected(root, q, end)
                group = tuple(r for r in group if affected(r, q, end) == seen)
                total -= price
                used += 1
                k -= 1
                steps.append(f"probe {q} -> {seen.start}..{seen.stop - 1}")
            else:
                cut = end - h + 1
                lit = operate(root, dark, commands(q, cut, dark))
                hit = lit == set(range(cut))
                group = tuple(r for r in group if (r == q) == hit)
                total += UNIT * hit - 1
                h -= 1
                steps.append(f"try {q}, cut {cut} -> {int(hit)}")
            assert root in group
        traces[root] = steps
    assert (total, used) == (value.ticks, value.probes)
    return dict(net=str(Fraction(total, n * UNIT)), probes=str(Fraction(used, n)),
                first=value.action, sites=selected, traces=traces)


def results():
    return dict(locks=locks(),
                paths={n: [path_counts(n, k) for k in range(4)] for n in (3, 5, 7, 9, 15)},
                online=[dict(h=h, price_ticks=p, mode=mode, **optimize(7, h, 2, p, mode))
                        for h in (1, 4) for p in (6, 30)
                        for mode in ("passive", "menu", "adaptive")])


if __name__ == "__main__":
    print(json.dumps(results(), indent=2))
