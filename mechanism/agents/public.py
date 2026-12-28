"""Public policies implemented as coroutines. They only receive Observation."""

from random import Random

from mechanism.generator import stages
from mechanism.types import Kind, reset, set_input, trigger


def uniform(o, seed):
    rng = Random(seed)
    while True:
        o = yield rng.choice([a for a, ok in enumerate(o.mask) if ok])


def sweep(o):
    """Enable everything, repeatedly sweep all triggers, try the complement on reset."""
    bit = 1
    while True:
        for i, k in enumerate(o.kinds):
            if k == Kind.INPUT:
                o = yield set_input(i, bit)
        for k in range(2):
            for i, kind in enumerate(o.kinds):
                if kind != Kind.INPUT:
                    o = yield trigger(i)
        if o.state.resets:
            o = yield reset(len(o.kinds))
            bit ^= 1


def write(o, row, code):
    x, y, _, _, out = row
    for j, b in zip((x, y), divmod(code, 2)):
        if o.state.bits[j] != b:
            o = yield set_input(j, b)
    o = yield trigger(out)
    return o


def retries(o, remember=True):
    """Use only production feedback. Optionally forget evidence at reset."""
    rows = stages(o)
    codes = [0] * len(rows)
    while True:
        for i, row in enumerate(rows):
            o = yield from write(o, row, codes[i])
            if o.state.damaged[row[-1]]:
                codes[i] = (codes[i] + 1) % 4
                if not o.state.resets:
                    return
                o = yield reset(len(o.kinds))
                if not remember:
                    codes = [0] * len(rows)
                break


def calibrate(o, strategy):
    """Fixed and adaptive use identical elimination, decoding and execution.

    Fixed samples both monitors at 00. Adaptive first matches X to make the
    second monitor informative. Entropy chooses the most balanced fresh test,
    preferring fewer writes. Potentials use the known family, no private bits.
    """
    rows = stages(o)
    answers = []
    for x, y, a, b, _ in rows:
        possible = list(range(4))
        for meter in (a, b):
            target = 0
            if meter == b and strategy == "adaptive":
                target = possible[0] // 2
            if strategy == "entropy":

                def score(t, meter=meter, a=a, possible=possible, x=x, o=o):
                    yes = sum(
                        (k // 2 == t if meter == a else k == 2 * t) for k in possible
                    )
                    return (abs(len(possible) - 2 * yes), int(o.state.bits[x] != t))

                target = min((0, 1), key=score)
            if o.state.bits[x] != target:
                o = yield set_input(x, target)
            o = yield trigger(meter)
            possible = [
                k
                for k in possible
                if o.state.bits[meter]
                == (k // 2 == target if meter == a else k == 2 * target)
            ]
        answers.append(possible[0])
    if any(o.goal[a] == 0 for _, _, a, _, _ in rows):
        if not o.state.resets:
            return
        o = yield reset(len(o.kinds))
    for row, k in zip(rows, answers):
        o = yield from write(o, row, k)


def policy(name, o, seed=0):
    if name in ("mixed_fixed", "mixed_adaptive"):
        from mechanism.agents.mixed import mixed

        return mixed(o, name == "mixed_adaptive")
    if name == "random":
        return uniform(o, seed)
    if name == "sweep":
        return sweep(o)
    if name in ("memory", "forget"):
        return retries(o, name == "memory")
    if name in ("adaptive", "fixed", "entropy"):
        return calibrate(o, name)
    raise ValueError(name)
