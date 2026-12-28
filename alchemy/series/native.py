"""Generate and run official slot-based episodes matching a public manifest."""

from functools import lru_cache

import numpy as np
from dm_alchemy import symbolic_alchemy as sa
from dm_alchemy.types import graphs, utils
from dm_alchemy.types import stones_and_potions as sp

from ..agents import unpack
from .core import Episode, catalog, schedule


@lru_cache(None)
def tables():
    _, perm = sa.precomputed_maps.get_perm_index_conversion()
    return (list(graphs.graph_distr(graphs.possible_constraints())), sp.possible_potion_maps(perm))


def make_native(plan, world, prior="chain"):
    g, m = catalog(prior).rules[world]
    gs, ms = tables()
    chem = utils.Chemistry(ms[m], sp.StoneMap(np.ones(3, int)), gs[g], np.eye(3))
    rows = [[sp.latent_stone_from_index(i) for i in row.stones()] for row in plan]
    pots = [
        [ms[m].apply(sp.PerceivedPotion(row.color // 2, 2 * (row.color % 2) - 1))] for row in plan
    ]
    return sa.get_symbolic_alchemy_fixed(utils.EpisodeItems(pots, rows), chem)


def check(plan, world, slots, prior="chain"):
    small = Episode(plan, world, prior)
    env = make_native(plan, world, prior)
    state = env.reset()
    for t, (r, slot) in enumerate(zip(plan, slots, strict=True)):
        obs, pots = unpack(state.observation["symbolic_obs"])
        assert pots == {0: r.color} and env.trial_number == t
        assert [o[0] for o in obs.values()] == [tuple(sp.index_to_coords(s)) for s in r.stones()]
        assert all(o[1] == (1 if r.upgrade else -1) for o in obs.values())
        outcome, total = 0, 0
        for step in range(20):
            stones, _ = unpack(state.observation["symbolic_obs"])
            if step == 0 and slot != -1:
                cmd = 2 + 13 * int(slot)
            else:
                cmd = next((1 + 13 * i for i, (_, v) in stones.items() if v > 0), 0)
            state = env.step(cmd)
            total += int(state.reward)
            if step == 0 and slot != -1:
                after, remaining = unpack(state.observation["symbolic_obs"])
                assert not remaining
                for axis, (x, y) in enumerate(zip(stones[slot][0], after[slot][0])):
                    if x != y:
                        assert outcome == 0
                        outcome = 1 + axis * 2 + int(y > x)
        assert (outcome, total, state.last()) == small.step(slot)
    return 20 * len(plan)


if __name__ == "__main__":
    rng = np.random.default_rng(591)
    steps = 0
    for prior in ("open", "chain", "other", "all"):
        for i, k in enumerate([1, 3, 5, 7] * 4):
            plan = schedule(991000 + i, k)
            slots = [int(rng.integers(-1, len(r.targets))) for r in plan]
            steps += check(plan, int(rng.integers(len(catalog(prior).rules))), slots, prior)
    print(steps, "official steps matched")
