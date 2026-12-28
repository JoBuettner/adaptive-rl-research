"""Hand-authored counterexamples, independent of the procedural generator."""

from mechanism.types import Kind, Op, Rule, World, reset, set_input, trigger

I = Rule(Kind.INPUT)


def order():
    # Preserve XOR in a latch before setting both inputs to make AND true.
    rules = (
        I,
        I,
        Rule(Kind.GATE, (0, 1), (1, 1)),
        Rule(Kind.GATE, (0, 1), (1, 1), Op.XOR),
        Rule(Kind.LATCH, (3,), (1,)),
        Rule(Kind.GATE, (2, 4), (1, 1)),
    )
    return World(rules, (-1,) * 5 + (1,), 10, 1)


def recovery():
    # An early failed activation destroys F until a physical reset.
    rules = order().rules[:-1] + (Rule(Kind.LATCH, (2, 4), (1, 1), lockout=True),)
    return World(rules, (-1,) * 5 + (1,), 8, 1)


def inhibit():
    rules = (
        I,
        I,
        Rule(Kind.GATE, (0, 1), (1, 0), Op.OR),
        Rule(Kind.LATCH, (0, 2), (0, 1), lockout=True),
    )
    return World(rules, (-1, -1, -1, 1), 5, 0)


EXAMPLES = {"order": order, "recovery": recovery, "inhibit": inhibit}
SOLUTION = (
    set_input(0, 1),
    trigger(3),
    trigger(4),
    set_input(1, 1),
    trigger(2),
    trigger(5),
)
REPLAYS = {
    "order": SOLUTION,
    "recovery": (trigger(5), reset(6), *SOLUTION),
    "inhibit": (trigger(2), trigger(3)),
}
