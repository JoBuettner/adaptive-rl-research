"""Public decoder for crossed binary monitors of unknown AND, OR or XOR type."""

from functools import cache
from itertools import permutations, product

from mechanism.generator import stages
from mechanism.types import Op, set_input, trigger

POINTS = tuple(product((0, 1), repeat=2))
PRIOR = tuple(product((0, 1), Op))


def response(u, hypothesis, point):
    v, op = hypothesis
    a, b = point[0] == u, point[1] == v
    return (a and b, a or b, a != b)[op]


def distance(p, q):
    return int(p[0] != q[0]) + int(p[1] != q[1])


@cache
def design(u, belief, position, script=None):
    """Minimize total local action count over compatible hypotheses.

    Include eventual writes, exclude the common initial unary read and final
    output trigger. Fixed order may stop as soon as the answer is unique.
    """
    values = {v for v, _ in belief}
    if len(values) == 1:
        return len(belief) * distance(position, (u, belief[0][0])), None
    choices = []
    for q in POINTS if script is None else script[:1]:
        groups = tuple(
            tuple(h for h in belief if response(u, h, q) == b) for b in (0, 1)
        )
        if script is None and not all(groups):
            continue
        cost = len(belief) * (1 + distance(position, q))
        for group in groups:
            if group:
                cost += design(u, group, q, None if script is None else script[1:])[0]
        choices.append((cost, q))
    return min(choices)


@cache
def fixed_order():
    # Pick a single physical test sequence before either reading.
    return min(
        permutations(POINTS),
        key=lambda script: sum(design(u, PRIOR, (0, 0), script)[0] for u in (0, 1)),
    )


def mixed(o, adaptive):
    rows = stages(o)
    desired = {}
    for x, _, unary, binary, _ in rows:
        y = o.ports[binary][1]
        o = yield trigger(unary)
        u = 1 - o.state.bits[unary]
        belief = PRIOR
        script = None if adaptive else fixed_order()
        while True:
            _, q = design(u, belief, (o.state.bits[x], o.state.bits[y]), script)
            if q is None:
                break
            for site, value in zip((x, y), q):
                if o.state.bits[site] != value:
                    o = yield set_input(site, value)
            o = yield trigger(binary)
            belief = tuple(
                h for h in belief if response(u, h, q) == o.state.bits[binary]
            )
            if script is not None:
                script = script[1:]
        desired[x], desired[y] = u, belief[0][0]
    for x, y, _, _, out in rows:
        for j in (x, y):
            if o.state.bits[j] != desired[j]:
                o = yield set_input(j, desired[j])
        o = yield trigger(out)
