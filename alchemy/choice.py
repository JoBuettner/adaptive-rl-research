"""A small distribution of legal Symbolic Alchemy episodes with a probe choice.

The condition (useful, redundant or short) is fixed and announced per run.
All other task information available to a policy comes from ordinary observations.
"""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from dm_alchemy import symbolic_alchemy as sa
from dm_alchemy.types import graphs, utils
from dm_alchemy.types import stones_and_potions as sp

from .agents import unpack

ROOT = Path("scratch/acquire")
CONDITIONS = ("useful", "redundant", "short")


def fixture(route, axis, reverse, order, final_order, condition):
    """Evaluator only. route and axis are independent fair hidden bits."""
    assert condition in CONDITIONS
    # X or Y is free. Both other axes require that coordinate to be high.
    constraint = [["X", "*", "*"], ["*", "X", "*"], ["*", "*", "X"]]
    for dim in range(3):
        if route != dim:
            constraint[dim][route] = "1"
    graph = graphs.create_graph_from_constraint(constraint)
    mapping = sp.PotionMap([axis, 1 - axis, 2], [1, 1, 1])
    chem = utils.Chemistry(mapping, sp.StoneMap(np.ones(3, int)), graph, np.eye(3))

    def stage(reverse_order):
        return [5, 6] if reverse_order else [6, 5]

    rows = [[1 if reverse else 2], stage(order)]  # cue lacks Z, and one of X,Y
    vials = [(2, 1), (0, -1)]
    if condition != "short":
        final = stage(final_order)
        rows.append(final if condition == "useful" else [final[0]] * 2)
        vials.append((0, 1))
    stones = [[sp.latent_stone_from_index(i) for i in row] for row in rows]
    pots = [[mapping.apply(sp.PerceivedPotion(dim, direction))] for dim, direction in vials]
    return sa.get_symbolic_alchemy_fixed(utils.EpisodeItems(pots, stones), chem)


def make(seed, condition="useful"):
    """Draw a fresh episode. Call make again for a new world, reset replays this draw."""
    return fixture(*map(int, np.random.default_rng(seed).integers(2, size=5)), condition)


def locate(stones, axis):
    return next(i for i, (coords, _) in stones.items() if coords[axis] == -1)


def bank(stones):
    return next((1 + 13 * i for i, (_, v) in stones.items() if v > 0), 0)


def execute(env, condition, policy, supplied=None):
    """All decisions except the explicitly labeled free-answer control use public history."""
    t = env.reset()
    route = guess = target = None
    totals = []
    details = []
    for trial in range(2 if condition == "short" else 3):
        score = 0
        for step in range(20):
            stones, pots = unpack(t.observation["symbolic_obs"])
            a = bank(stones)
            if step == 0:
                assert pots == {0: [5, 0, 1][trial]}
                if trial == 0:
                    a = 2
                    cue = stones[0][0].index(1)
                elif trial == 1:
                    if policy == "adaptive" and condition == "useful" or policy == "always":
                        target = 1 - route
                    elif policy in ("X", "Y"):
                        target = int(policy == "Y")
                    elif policy == "first":
                        target = stones[0][0].index(-1)
                    if target is not None:
                        a = 2 + 13 * locate(stones, target)
                else:
                    if policy == "supplied":
                        assert supplied is not None
                        guess = supplied
                    # If uncertain, either guess has the same expected value.
                    slot = 0 if guess is None or condition == "redundant" else locate(stones, guess)
                    a = 2 + 13 * slot
            t = env.step(a)
            score += int(t.reward)
            if step == 0 and a in (2, 15):
                i = (a - 2) // 13
                after = unpack(t.observation["symbolic_obs"])[0][i][1]
                changed = after != stones[i][1]
                if trial == 0:
                    route = cue if changed else 1 - cue
                if trial == 1 and target == 1 - route:
                    guess = route if changed else 1 - route
                details.append((trial, i, stones[i][1], after))
        totals.append(score)
    assert t.last()
    return totals, target, guess, details


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    rows = []
    for cond in CONDITIONS:
        for bits in product(range(2), repeat=5):
            route, axis, reverse, order, final_order = bits
            env = fixture(*bits, cond)
            for name in ["bank", "X", "Y", "first", "adaptive", "always", "supplied"]:
                total, target, guess, trace = execute(
                    env, cond, name, axis if name == "supplied" else None
                )
                if name == "adaptive" and cond == "useful":
                    assert target == 1 - route and guess == axis
                rows.append(
                    {
                        "condition": cond,
                        "route": route,
                        "axis": axis,
                        "reverse": reverse,
                        "order": order,
                        "final_order": final_order,
                        "policy": name,
                        "missing": target,
                        "guess": guess,
                        "score": sum(total),
                        "curve": " ".join(map(str, total)),
                        "trace": json.dumps(trace),
                    }
                )
    with (ROOT / "choice.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    out = {}
    for cond in CONDITIONS:
        out[cond] = {
            name: float(
                np.mean(
                    [r["score"] for r in rows if r["condition"] == cond and r["policy"] == name]
                )
            )
            for name in sorted({r["policy"] for r in rows})
        }
    print(out)
    (ROOT / "choice.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
