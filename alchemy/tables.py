"""Generate fast training tables and audit tapes using the pinned upstream code."""

import argparse
from pathlib import Path

import numpy as np
from dm_alchemy import symbolic_alchemy as sa
from dm_alchemy.types import graphs
from dm_alchemy.types import stones_and_potions as sp

from .agents import unpack
from .study import LEVELS


def tables():
    gs = graphs.graph_distr(graphs.possible_constraints())
    _, perm = sa.precomputed_maps.get_perm_index_conversion()
    maps = sp.possible_potion_maps(perm)
    colors = np.array(
        [[m.apply_inverse(p).index() for p in sp.possible_latent_potions()] for m in maps],
        dtype=np.int32,
    )
    view = np.zeros((8, 4, 9, 7), np.float32)
    for i, m in enumerate(sp.possible_stone_maps()):
        for j, r in enumerate(sp.possible_rotations()):
            for k, s in enumerate(sp.possible_latent_stones()):
                o = sp.unalign(m.apply_inverse(s), r)
                view[i, j, k, :3] = o.perceived_coords
                view[i, j, k, 3 + (o.reward + 3) // 2] = 1
    trans = np.zeros((len(gs), 9, 7), np.int32)
    trans[:, :, 6] = 8
    trans[:, 8, :] = 8
    for g, graph in enumerate(gs):
        nodes = [graph.node_list.get_node_by_coords(list(sp.index_to_coords(s))) for s in range(8)]
        for s in range(8):
            for p in range(6):
                axis = p // 2
                dst = s ^ (1 << axis)
                moves = (dst >> axis) % 2 == p % 2 and graph.edge_list.has_edge(
                    nodes[s], nodes[dst]
                )
                trans[g, s, p] = dst if moves else s
    return {
        "view": view,
        "trans": trans,
        "colors": colors,
        "prior": np.array(list(gs.values()), np.float32),
        "difficulty": np.array(
            graphs.get_num_constraints([graphs.constraint_from_graph(g) for g in gs]), np.int32
        ),
    }


def seed_draw(seed, data):
    # Same sequence of RNG calls as get_symbolic_alchemy_level(...).reset().
    rng = np.random.RandomState(seed)
    m, s = rng.randint(48), rng.randint(8)
    g, r = rng.choice(109, p=data["prior"]), rng.choice(4)
    draws = [(rng.randint(8, size=3), rng.randint(6, size=12)) for _ in range(10)]
    stones, vials = map(np.array, zip(*draws))
    counts = np.array([np.bincount(row, minlength=6) for row in data["colors"][m, vials]])
    return m, s, g, r, stones, counts


def replay(seed, data, moves=None):
    """Expand type choices to legal slot commands. Check every public state and payout."""
    env = sa.get_symbolic_alchemy_level(LEVELS["rotated"], seed=seed)
    t = env.reset()
    m, s, g, r, stones, counts = seed_draw(seed, data)
    inverse = data["colors"][m].argsort()
    rng = np.random.default_rng(seed + 101)
    scores = []
    for trial in range(10):
        st, ct = stones[trial].copy(), counts[trial].copy()
        stopped, score = False, 0
        for step in range(20):
            obs, pots = unpack(t.observation["symbolic_obs"])
            assert env.trial_number == trial
            assert np.array_equal(ct, np.bincount(list(pots.values()), minlength=6))
            for i, x in enumerate(st):
                assert (i in obs) == (x != 8)
                if i in obs:
                    v = data["view"][s, r, x]
                    assert obs[i] == (tuple(v[:3]), 2 * v[3:].argmax() - 3)
            if moves is None:
                a = (
                    int(rng.choice([7 * i + p for i in obs for p in set(pots.values()) | {6}]))
                    if obs
                    else 21
                )
            else:
                a = moves[trial, step] if step < 15 else 21
            cmd, rew = 0, 0
            if a == 21:
                stopped = True
            else:
                assert not stopped
                i, p = divmod(int(a), 7)
                assert i in obs
                if p == 6:
                    cmd = 1 + 13 * i
                    rew = 15 if obs[i][1] == 3 else obs[i][1]
                    st[i] = 8
                else:
                    cmd = 2 + 13 * i + next(k for k in pots if pots[k] == p)
                    st[i] = data["trans"][g, st[i], inverse[p]]
                    ct[p] -= 1
            t = env.step(cmd)
            assert t.reward == rew and t.last() == (trial == 9 and step == 19)
            score += rew
        scores.append(score)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("scratch/chem"))
    parser.add_argument("--check", type=Path, nargs="*")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    data = tables()
    if args.check:
        for path in args.check:
            d = np.load(path)
            for seed, actions, returns in zip(d["seeds"], d["moves"], d["scores"], strict=True):
                assert np.array_equal(replay(int(seed), data, actions), returns)
            print(path, len(d["seeds"]) * 200, "steps verified")
    else:
        for seed in range(20):
            replay(seed, data)
        print("4000 random-play steps verified")
        np.savez(args.root / "tables.npz", **data)
        for name, base, n in [("dev", 876100, 64), ("audit", 871000, 1024)]:
            parts = zip(*(seed_draw(base + i, data) for i in range(n)))
            np.savez(
                args.root / (name + ".npz"),
                seeds=np.arange(base, base + n),
                **{k: np.array(v, np.int32) for k, v in zip("msgrxc", parts, strict=True)},
            )
