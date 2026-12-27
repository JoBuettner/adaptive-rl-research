"""Diagnostic policies for the 39-feature slot interface. No access to chemistry."""
from random import Random

PUBLIC = ('bank', 'reactive', 'reset', 'sign', 'carry', 'passive', 'probe')


def unpack(obs):
    """Integer stone features (including indicator) and public potion type per slot."""
    stones = {i: (tuple(int(x) for x in obs[j:j+3]), round(float(obs[j+3])*3))
              for i, j in enumerate(range(0, 15, 5)) if not obs[j+4]}
    potions = {i: round(float(obs[j])*3)+3
               for i, j in enumerate(range(15, 39, 2)) if not obs[j+1]}
    return stones, potions


class Player:
    def __init__(self, mode, choice_key):
        if mode not in PUBLIC:
            raise ValueError(mode)
        self.mode = mode
        self.signs = {}
        self.effects = {}
        self.rng = Random(choice_key)
        self.pending = None
        self.first_known = 0

    def act(self, obs, trial, step):
        stones, potions = unpack(obs)
        if step == 0:
            self.pending = None
            if self.mode == 'reset':
                self.signs.clear()
            if self.mode in ('reset', 'sign'):
                self.effects.clear()
        if self.pending is not None:
            slot, before, color = self.pending
            delta = stones[slot][1] - before[1]
            sign = (delta > 0) - (delta < 0)
            self.effects[before, color] = sign
            if sign:
                # The two members of each publicly encoded pair are opposites.
                assert self.signs.get(color, sign) == sign
                self.signs[color] = sign
                self.signs[color ^ 1] = -sign
            self.pending = None
        if not trial and step == 4:
            self.first_known = len(self.signs) // 2

        # A controlled four-action opening, with identical stone schedule.
        if not trial and step < 4 and self.mode in ('passive', 'probe'):
            slot = step % 3
            options = list(potions)
            if self.mode == 'probe':
                unknown = [i for i in options if potions[i] not in self.signs]
                options = unknown or options
            p = self.rng.choice(options)
            self.pending = (slot, stones[slot], potions[p])
            return 2 + slot * 13 + p

        for slot, (_, value) in stones.items():
            if value == 3:
                return 1 + slot * 13
        best = None
        if self.mode != 'bank':
            for slot, stone in stones.items():
                for p, color in potions.items():
                    if self.mode == 'reactive':
                        priority = 0
                    else:
                        effect = self.effects.get((stone, color))
                        if effect == 0 or self.signs.get(color) == -1:
                            continue
                        priority = 2 if effect == 1 else self.signs.get(color, 0)
                    # Try the most valuable stone first, break ties by slot.
                    candidate = (stone[1], priority, -slot, -p)
                    if best is None or candidate > best:
                        best = candidate
        if best is not None:
            slot, p = -best[2], -best[3]
            if self.mode != 'reactive':
                self.pending = (slot, stones[slot], potions[p])
            return 2 + slot * 13 + p
        return next((1 + i * 13 for i, (_, value) in stones.items() if value > 0), 0)
