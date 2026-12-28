"""Reapply the public memory heuristic to the matched inventories and opening test."""

import csv
import functools
import operator
from pathlib import Path

import numpy as np

from .agents import Player, unpack
from .pairs import transitions

ROOT = Path("scratch/chem")


def simulate(db, worlds, i, mode, colors, alternate=None, forced=None):
    player = Player(mode, 0)
    m, s, g, r = (worlds[k][i] for k in "msgr")
    if alternate is not None:
        m, g = alternate
    table = transitions(db, m, g)
    view = db["view"][s, r]
    features = [[*v[:3], (2 * v[3:].argmax() - 3) / 3, 0.0] for v in view]
    scores, opening = [], []
    for trial in range(10):
        st = worlds["x"][i, trial].copy()
        pots = colors[trial]
        obs = functools.reduce(operator.iadd, [features[x] for x in st], []) + functools.reduce(
            operator.iadd, [[p / 3.0 - 1.0, 0.0] for p in pots], []
        )
        score = 0
        for step in range(15):
            cmd = player.act(obs, trial, step)
            if trial == 0 and step < 4:
                if forced is not None:
                    cmd = forced[step]
                    player.pending = None
                opening.append(cmd)
            if cmd == 0:
                if trial == 0 and step < 4:
                    continue
                break
            slot, b = divmod(cmd - 1, 13)
            assert not obs[5 * slot + 4]
            if b == 0:
                base = round(obs[5 * slot + 3] * 3)
                score += 15 if base == 3 else base
                obs[5 * slot + 4] = 1
            else:
                p = b - 1
                assert not obs[16 + 2 * p]
                if forced is not None and trial == 0 and step < 4:
                    player.pending = (slot, unpack(obs)[0][slot], pots[p])
                obs[16 + 2 * p] = 1
                st[slot] = table[st[slot], pots[p]]
                obs[5 * slot : 5 * slot + 5] = features[st[slot]]
        scores.append(score)
        if alternate is not None:
            break
    return scores, opening


def main():
    db = dict(np.load(ROOT / "tables.npz"))
    worlds = dict(np.load(ROOT / "audit.npz"))
    rng = np.random.default_rng(411)
    rows = []
    for i, seed in enumerate(worlds["seeds"]):
        source = np.random.RandomState(seed)
        m = source.randint(48)
        source.randint(8)
        source.choice(109, p=db["prior"])
        source.choice(4)
        colors = []
        for t in range(10):
            assert np.array_equal(source.randint(8, size=3), worlds["x"][i, t])
            colors.append(db["colors"][m, source.randint(6, size=12)].tolist())
        alternate = rng.integers(48), rng.choice(109, p=db["prior"])
        _, donor = simulate(db, worlds, i, "carry", colors, alternate=alternate)
        base, opening = simulate(db, worlds, i, "carry", colors)
        reset, _ = simulate(db, worlds, i, "reset", colors)
        reactive, _ = simulate(db, worlds, i, "reactive", colors)
        bank, _ = simulate(db, worlds, i, "bank", colors)
        forced, _ = simulate(db, worlds, i, "carry", colors, forced=donor)
        assert base[0] == reset[0] and donor[0] == opening[0]
        if donor == opening:
            assert forced == base
        rows.append(
            [
                seed,
                sum(base),
                sum(reset),
                sum(forced),
                int(opening != donor),
                base[0] - forced[0],
                sum(base[1:]) - sum(forced[1:]),
                sum(reactive),
                sum(bank),
            ]
        )
    with (ROOT / "control.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "seed",
                "carry",
                "reset",
                "yoked",
                "changed",
                "first_gain",
                "later_gain",
                "reactive",
                "bank",
            ]
        )
        writer.writerows(rows)
    print(np.mean(rows, 0))


if __name__ == "__main__":
    main()
