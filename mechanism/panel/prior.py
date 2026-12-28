"""Finite public priors for small-panel diagnostics. Each bit selects a hypothesis."""

from functools import lru_cache
from itertools import combinations, product
from math import comb

import numpy as np

from mechanism.types import Op


def mask(column):
    return int.from_bytes(np.packbits(column, bitorder="little").tobytes(), "little")


def assignments(sensors, mixed, anchors):
    """Enumerate operator vectors, each with a complete IID calibration bank."""
    if not mixed:
        yield (Op.AND,) * sensors
        return
    for k in range(1, sensors + 1) if anchors is None else (anchors,):
        for where in combinations(range(sensors), k):
            for types in product((Op.AND, Op.OR), repeat=k):
                row = [Op.XOR] * sensors
                for j, op in zip(where, types):
                    row[j] = op
                yield tuple(row)


@lru_cache(maxsize=12)
def basis(n, sensors, mixed, anchors):
    count = (
        1
        if not mixed
        else (
            3**sensors - 1 if anchors is None else comb(sensors, anchors) * 2**anchors
        )
    )
    size = count * 2**n
    if not 0 < size <= 2_000_000:
        raise ValueError("use a smaller panel for the finite-prior reference")
    ops = np.array(list(assignments(sensors, mixed, anchors)))
    values = np.arange(2**n)
    labels = tuple(mask(np.tile((values >> j) & 1, count)) for j in range(n))
    types = tuple(tuple(mask(np.repeat(col == v, 2**n)) for v in Op) for col in ops.T)
    return (1 << size) - 1, labels, types


def matches(bits, pair):
    i, j = pair
    return (
        ~bits[i] & ~bits[j],
        ~bits[i] & bits[j],
        bits[i] & ~bits[j],
        bits[i] & bits[j],
    )


class Prior:
    """Construct from public edges and family, never a particular trial."""

    def __init__(self, edges, mixed=True, anchors=None):
        n = 1 + max(max(e) for e in edges)
        self.all, self.labels, types = basis(n, len(edges), mixed, anchors)
        self.queries = []
        for pair, (both, either, relative) in zip(edges, types):
            answers = matches(self.labels, pair)
            for p in range(4):
                absolute = (answers[p] & both) | (~answers[3 - p] & either)
                unequal = (answers[p ^ 1] | answers[p ^ 2]) & relative
                self.queries.append(absolute | unequal)

    def targets(self, order):
        return tuple(v & self.all for v in matches(self.labels, order))


def deploy(belief, targets, xy, h):
    """Highest posterior mass reachable before the deadline. Ties use lower dials."""
    return max(
        ((belief & t).bit_count(), -p)
        for p, t in enumerate(targets)
        if (xy ^ p).bit_count() < h
    )


def select(belief, targets, xy, h, queries, allowed=None):
    """Prefer one-step MAP gains per action, then a balanced split per action."""
    current = deploy(belief, targets, xy, h)[0]
    if h == 1 or current == belief.bit_count():
        return None
    best = None
    for q in range(len(queries)) if allowed is None else allowed:
        p = q % 4
        cost = 1 + (xy ^ p).bit_count()
        if cost >= h:
            continue
        yes = belief & queries[q]
        no = belief ^ yes
        if not yes or not no:
            continue
        future = (
            deploy(yes, targets, p, h - cost)[0] + deploy(no, targets, p, h - cost)[0]
        )
        if future < current or (future == current and h - cost == 1):
            continue
        key = (
            (future - current) / cost,
            min(yes.bit_count(), no.bit_count()) / cost,
            -q,
        )
        if best is None or key > best:
            best = key
    return None if best is None else -best[-1]


def sweep(edges):
    return tuple(i * 4 + p for p in (0, 1, 3, 2) for i in range(len(edges)))


def next_test(belief, targets, xy, h, prior, script, mode):
    if mode == "greedy":
        return select(belief, targets, xy, h, prior.queries), script
    if mode not in ("fixed", "skip"):
        raise ValueError(mode)
    if any((belief & t) == belief for t in targets):
        return None, script
    for index, q in enumerate(script):
        yes = belief & prior.queries[q]
        if mode == "skip" and yes in (0, belief):
            continue
        cost = 1 + (xy ^ (q % 4)).bit_count()
        if h - cost < 3:
            if cost >= h:
                return None, script[index:]
            gain = (
                sum(deploy(b, targets, q % 4, h - cost)[0] for b in (yes, belief ^ yes))
                - deploy(belief, targets, xy, h)[0]
            )
            if gain <= 0:
                return None, script[index:]
        return q, script[index + 1 :]
    return None, ()


def winning(prior, targets, script, mode, h, belief=None):
    """Bit set of successful hypotheses under the specified public decisions."""

    def visit(b, xy, left, plan):
        q, rest = next_test(b, targets, xy, left, prior, plan, mode)
        if q is None:
            return b & targets[-deploy(b, targets, xy, left)[1]]
        yes = b & prior.queries[q]
        remaining = left - 1 - (xy ^ (q % 4)).bit_count()
        return sum(
            visit(part, q % 4, remaining, rest) for part in (yes, b ^ yes) if part
        )

    return visit(prior.all if belief is None else belief, 0, h, script)


def choose_script(prior, belief, edges, order, h):
    from mechanism.panel.challenge import scripts

    targets = prior.targets(order)

    def score(script):
        return winning(prior, targets, script, "fixed", h, belief).bit_count()

    return max(scripts(edges, order), key=score)


def controller(o, *, mode, mixed=True, anchors=None, memory=True, order=None):
    """Public acquisition and decoding for reset-free trials.

    Fixed and skip carry a cursor across orders. All strategies update their
    beliefs from production outcomes as well as measurements.
    """
    from mechanism.types import set_input, trigger

    if o.machine.state.resets:
        raise ValueError("this reference assumes no retries")
    prior = Prior(o.edges, mixed, anchors)
    script = sweep(o.edges) if order is None else tuple(order)
    belief = prior.all
    while True:
        targets = prior.targets(o.order)
        if mode == "library":
            script = choose_script(
                prior, belief, o.edges, o.order, o.machine.state.steps
            )
        xy = 0
        while True:
            h = o.machine.state.steps
            if mode == "none":
                q = None
            elif mode == "local":
                possible = [
                    q
                    for q in range(len(prior.queries))
                    if set(o.edges[q // 4]).intersection(o.order)
                ]
                q = select(belief, targets, xy, h, prior.queries, possible)
            else:
                q, script = next_test(
                    belief,
                    targets,
                    xy,
                    h,
                    prior,
                    script,
                    "fixed" if mode == "library" else mode,
                )
            p = -deploy(belief, targets, xy, h)[1] if q is None else q % 4
            for site, value in enumerate(divmod(p, 2)):
                if o.machine.state.bits[site] != value:
                    o = yield set_input(site, value)
            xy = p
            if q is None:
                o = yield trigger(2 + len(o.edges))
                yes = belief & targets[p]
                belief = yes if o.last_reward else belief ^ yes
                if not memory:
                    belief = prior.all
                    script = sweep(o.edges)
                break
            o = yield trigger(2 + q // 4)
            yes = belief & prior.queries[q]
            belief = yes if o.last_reading else belief ^ yes
            if not belief:
                raise ValueError("observation excludes the specified prior")
