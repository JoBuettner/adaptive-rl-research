"""Canonicalize using public wires. Remap the whole world before simulating."""

from dataclasses import replace

from mechanism.generator import generate, stages
from mechanism.reference.simulator import initialize, observe
from mechanism.simulator import pack


def canonical(w):
    order = [j for row in stages(observe(w, initialize(w))) for j in row]
    inv = {j: i for i, j in enumerate(order)}
    return replace(
        w,
        rules=tuple(
            replace(w.rules[j], parents=tuple(inv[k] for k in w.rules[j].parents))
            for j in order
        ),
        goal=tuple(w.goal[j] for j in order),
    )


def bank(c, start, count, split="iid"):
    return pack(
        [canonical(generate(c, i, split).world) for i in range(start, start + count)]
    )
