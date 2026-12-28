"""Public-layout recurrence and hidden-system collisions in the random tree studies."""

import csv
import sys
from collections import Counter

from mechanism.panel.core import Config, generate

TRAIN = range(80000, 80512)
EVAL = range(82000, 82256)
BANKS = (
    ("M8_tree", Config(4, 6, 3, mixed=True, anchors=1), EVAL),
    ("M8_large", Config(8, 12, 6, mixed=True, anchors=1), EVAL),
    ("V2_sample", Config(8, 12, 6, mixed=True, anchors=1), range(300000, 301024)),
)


def signature(t, *, first_only, hidden):
    """Canonical oriented tree with ordered endpoint markings, up to X/Y swap.

    For a fixed axis convention, the first X endpoint fixes a root. Sorting
    subtrees removes sensor and label numbering. An edge carries its direction
    and optionally its operation. Each vertex carries all its order roles and
    optionally its calibration. Only use within one config.
    """
    if len(t.edges) != len(t.settings) - 1:
        raise ValueError("this audit requires a tree")
    orders = t.orders[:1] if first_only else t.orders
    adj = [[] for _ in t.settings]
    for (a, b), rule in zip(t.edges, t.worlds[0].rules[2:-1], strict=True):
        op = int(rule.op) if hidden else None
        adj[a].append((b, 0, op))
        adj[b].append((a, 1, op))

    def rooted(axis):
        roles = [[] for _ in t.settings]
        for j, pair in enumerate(orders):
            roles[pair[axis]].append(2 * j)
            roles[pair[1 - axis]].append(2 * j + 1)

        def encode(i, parent):
            children = sorted(
                (side ^ axis, op, encode(child, i))
                for child, side, op in adj[i]
                if child != parent
            )
            return tuple(roles[i]), t.settings[i] if hidden else None, tuple(children)

        return encode(orders[0][axis], None)

    return min(rooted(0), rooted(1))


def keys(t):
    bits = t.settings
    ops = tuple(r.op for r in t.worlds[0].rules[2:-1])
    yield "bits", bits
    yield "indexed_latent", (bits, ops)
    yield "exact_trial", (bits, ops, t.edges, t.orders)
    for first, name in [(True, "first"), (False, "all")]:
        for hidden, part in [(False, "layout"), (True, "system")]:
            yield name + "_" + part, signature(t, first_only=first, hidden=hidden)


def counts(c, seeds):
    bank = {}
    for i in seeds:
        for name, key in keys(generate(c, i)):
            bank.setdefault(name, Counter())[key] += 1
    return bank


def audit():
    for name, c, seeds in BANKS:
        assert not set(TRAIN).intersection(seeds)
        train = counts(c, TRAIN)
        held = counts(c, seeds)
        for k, values in held.items():
            shared = values.keys() & train[k].keys()
            yield [
                name,
                k,
                len(TRAIN),
                len(seeds),
                len(train[k]),
                len(values),
                len(shared),
                sum(values[v] for v in shared),
                max(values.values()),
            ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "study",
            "identity",
            "train",
            "eval",
            "train_unique",
            "eval_unique",
            "shared_unique",
            "eval_draws_seen",
            "max_eval_copies",
        ]
    )
    writer.writerows(audit())
