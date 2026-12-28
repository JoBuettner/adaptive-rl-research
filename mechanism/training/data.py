"""Canonicalize using public wires. Remap the whole world before simulating."""

from dataclasses import replace
from itertools import product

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
    if split == "census":
        # The M1 checkpoints draw from all codes in lexicographic order.
        if c.permute or c.mixed or c.topology == "random" or c.stages > 4:
            raise ValueError("census requires a small deterministic clean layout")
        return pack(
            [
                generate(c, 0, codes=codes).world
                for codes in product(range(4), repeat=c.stages)
            ]
        )
    return pack(
        [canonical(generate(c, i, split).world) for i in range(start, start + count)]
    )
