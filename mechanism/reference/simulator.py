"""Scalar specification. RESET is a physical action within a lifetime."""

from mechanism.types import Kind, Observation, Op, State, reset


def initialize(world):
    n = len(world.rules)
    return State((0,) * n, (False,) * n, world.horizon, world.resets)


def observe(world, state, *, wiring=True):
    kinds = tuple(r.kind for r in world.rules)
    ports = tuple(r.parents if wiring else () for r in world.rules)
    allowed = [
        flag
        for k in kinds
        for flag in (k == Kind.INPUT, k == Kind.INPUT, k != Kind.INPUT)
    ]
    allowed.append(state.resets > 0)
    done = state.terminal or state.steps == 0
    return Observation(
        kinds, ports, world.goal, state, tuple(x and not done for x in allowed)
    )


def step(world, state, action):
    """Return state, reward, terminated, truncated. Invalid public actions raise."""
    if state.terminal or state.steps <= 0 or not 0 <= action <= reset(len(world.rules)):
        raise ValueError("finished or invalid action")
    bits, damaged = list(state.bits), list(state.damaged)
    remaining = state.resets
    if action == reset(len(bits)):
        if not remaining:
            raise ValueError("no resets left")
        bits, damaged = [0] * len(bits), [False] * len(bits)
        remaining -= 1
    else:
        i, mode = divmod(action, 3)
        rule = world.rules[i]
        if (mode < 2) != (rule.kind == Kind.INPUT):
            raise ValueError("wrong operation")
        if mode < 2:
            bits[i] = mode
        elif not damaged[i] and not (bits[i] and rule.kind == Kind.LATCH):
            checks = [bits[j] == v for j, v in zip(rule.parents, rule.required)]
            ok = {Op.AND: all(checks), Op.OR: any(checks), Op.XOR: sum(checks) == 1}[
                rule.op
            ]
            bits[i] = int(ok)
            damaged[i] = rule.lockout and not ok
    win = all(g < 0 or (b == g and not d) for b, d, g in zip(bits, damaged, world.goal))
    s = State(tuple(bits), tuple(damaged), state.steps - 1, remaining, action, win)
    return s, int(win), win, not win and s.steps == 0
