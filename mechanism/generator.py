"""Generate permuted, linked calibration stages. Only the evaluator sees the witness."""

from dataclasses import dataclass
from random import Random

from mechanism.reference.simulator import initialize, step
from mechanism.types import Kind, Observation, Op, Rule, World, set_input, trigger


@dataclass(frozen=True)
class Config:
    stages: int = 1
    horizon: int = 5
    resets: int = 0
    destructive: bool = False
    topology: str = "random"
    permute: bool = True
    mixed: bool = False

    def __post_init__(self):
        if self.stages < 1 or self.horizon < 3 * self.stages or self.resets < 0:
            raise ValueError("need room for worst-case witnessed solution")
        if self.mixed and self.destructive:
            raise ValueError("mixed monitors require repeated readings")
        if self.topology not in ("random", "chain", "parallel"):
            raise ValueError("unknown topology")


@dataclass(frozen=True)
class Instance:
    world: World
    witness: tuple[int, ...]
    signature: tuple  # role-ordered hidden configuration before relabeling


def generate(c, seed, split="iid", *, codes=None):
    """Odd parity is withheld only when requested. Layout draws never depend on codes."""
    if split not in ("iid", "even", "odd"):
        raise ValueError(split)
    rng = Random(f"layout:{seed}")
    bits = Random(f"rules:{seed}")
    if codes is None:
        codes = [bits.randrange(4) for _ in range(c.stages)]
        if split != "iid":
            codes[-1] ^= (sum(v.bit_count() for v in codes) % 2) ^ int(split == "odd")
    if len(codes) != c.stages or any(v not in range(4) for v in codes):
        raise ValueError("invalid calibration")
    ids = list(range(5 * c.stages))
    if c.permute:
        rng.shuffle(ids)
    # Independent route permutation. Each Y feeds exactly one two-input monitor.
    routes = list(range(c.stages))
    ops = [Op.AND] * c.stages
    if c.mixed:
        Random(f"route:{seed}").shuffle(routes)
        operations = Random(f"ops:{seed}")
        ops = [operations.choice(list(Op)) for _ in routes]
    rules = {}
    goal = [-1] * len(ids)
    witness, parents = [], []
    for i, code in enumerate(codes):
        x, y, a, b, out = ids[i * 5 : i * 5 + 5]
        u, v = divmod(code, 2)
        pred = -1
        if i and c.topology != "parallel":
            pred = i - 1 if c.topology == "chain" else rng.randrange(i)
        parents.append(pred)
        rules[x] = rules[y] = Rule(Kind.INPUT)
        sensor = Kind.LATCH if c.destructive else Kind.GATE
        rules[a] = Rule(sensor, (x,), (u,), lockout=c.destructive)
        source = routes[i]
        rules[b] = Rule(
            sensor,
            (x, ids[5 * source + 1]),
            (u, codes[source] % 2),
            ops[i],
            lockout=c.destructive,
        )
        deps = (x, y) if pred < 0 else (x, y, ids[5 * pred + 4])
        required = (u, v) if pred < 0 else (u, v, 1)
        rules[out] = Rule(Kind.LATCH, deps, required, lockout=True)
        if c.destructive:
            goal[a] = goal[b] = 0
        goal[out] = 1
        witness.extend(set_input(j, 1) for j, on in ((x, u), (y, v)) if on)
        witness.append(trigger(out))
    w = World(
        tuple(rules[j] for j in range(len(ids))), tuple(goal), c.horizon, c.resets
    )
    s = initialize(w)
    for act in witness:
        s = step(w, s, act)[0]
    if not s.terminal:
        raise AssertionError("invalid witness")
    signature = (
        tuple(zip(parents, codes, routes, ops))
        if c.mixed
        else tuple(zip(parents, codes))
    )
    return Instance(w, tuple(witness), signature)


def stages(o: Observation):
    """Topological role order derived solely from public wires and goal flags."""
    pending = {j for j, g in enumerate(o.goal) if g == 1}
    rows = []
    port_to_monitor = {
        (p[0], len(p)): j for j, p in enumerate(o.ports) if p and o.goal[j] != 1
    }
    while pending:
        available = [j for j in pending if not pending.intersection(o.ports[j])]
        if not available:
            raise ValueError("cyclic ports")
        j = min(available)
        x, y = o.ports[j][:2]
        rows.append((x, y, port_to_monitor[x, 1], port_to_monitor[x, 2], j))
        pending.remove(j)
    return rows
