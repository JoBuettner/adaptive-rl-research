"""Can pair experiments predict untouched three-switch combinations?"""
from functools import cache
from fractions import Fraction
from itertools import combinations
import json

SWITCHES = "ABCDE"
PAIRS = tuple(map("".join, combinations(SWITCHES, 2)))
TRIPLES = tuple(map("".join, combinations(SWITCHES, 3)))
WORLDS = tuple((a, bc, rule) for a in SWITCHES for bc in PAIRS if a not in bc
               for rule in ("OR", "AND"))


def lights(world, switches):
    a, (b, c), rule = world
    if rule == "OR":
        return a in switches or (b in switches and c in switches)
    return a in switches and (b in switches or c in switches)


def mask(switches):
    return sum(1 << i for i, world in enumerate(WORLDS) if lights(world, switches))


ALL = (1 << len(WORLDS)) - 1
QUERIES = {pair: mask(pair) for pair in PAIRS}
TARGETS = tuple(map(mask, TRIPLES))


@cache
def payoff(group, joint):
    # All 60 output vectors are distinct. One joint answer can fit one world.
    if joint:
        return 1
    n = group.bit_count()
    hits = [(group & target).bit_count() for target in TARGETS]
    return sum(max(k, n - k) for k in hits)


@cache
def branches(group):
    return [(pair, yes, group ^ yes) for pair, mask in QUERIES.items()
            if (yes := group & mask) and yes != group]


@cache
def best(group, k, joint, greedy=False):
    """Sum correct over worlds. Break equal action values alphabetically."""
    if not k or group.bit_count() == 1:
        return payoff(group, joint), None
    choices = branches(group)
    if greedy:
        # Maximum one-step binary outcome entropy, independent of final score.
        def imbalance(split):
            return abs(split[1].bit_count() - split[2].bit_count())

        smallest = min(map(imbalance, choices))
        # Even break ties optimally for the final objective.
        choices = [split for split in choices if imbalance(split) == smallest]
    return max(((best(yes, k - 1, joint, greedy)[0] + best(no, k - 1, joint, greedy)[0], pair)
                for pair, yes, no in choices), key=lambda x: x[0])


def fixed(schedule, joint):
    groups = [ALL]
    for pair in schedule:
        mask = QUERIES[pair]
        groups = [child for g in groups for child in (g & mask, g & ~mask) if child]
    return sum(payoff(g, joint) for g in groups)


def trace(world, k, joint):
    group = ALL
    steps = []
    for left in range(k, 0, -1):
        _, pair = best(group, left, joint)
        if pair is None:
            break
        outcome = lights(world, pair)
        group &= QUERIES[pair] if outcome else ~QUERIES[pair]
        steps.append([pair, outcome, group.bit_count()])
    return steps


def results():
    assert all(len({tuple(lights(w, t) for t in items) for w in WORLDS}) == 60
               for items in (PAIRS, TRIPLES))
    tables = {}
    for joint in (True, False):
        rows = tables["all" if joint else "per_prediction"] = []
        for k in range(len(PAIRS) + 1):
            counts = {s: fixed(s, joint) for s in combinations(PAIRS, k)}
            schedule = max(counts, key=counts.get)
            rows.append(dict(k=k, denom=len(WORLDS) * (1 if joint else len(TRIPLES)),
                             fixed=counts[schedule], schedule=schedule,
                             random_fixed=str(Fraction(sum(counts.values()), len(counts))),
                             greedy=best(ALL, k, joint, True)[0], adaptive=best(ALL, k, joint)[0]))
    tables["example"] = [dict(world=w, steps=trace(w, 8, True)) for w in WORLDS[:2]]
    return tables


if __name__ == "__main__":
    print(json.dumps(results(), indent=2))
