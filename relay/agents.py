"""Diagnostic controls. No learned parameters, generator key or split label."""
from functools import cache
from itertools import product

from .env import FIRST, INSPECT, SECOND, actions, goal, move

PUBLIC = ('random', 'coupon', 'simple', 'blind', 'reset', 'myopic', 'active',
          'script', 'never', 'timed', 'fixed', 'replay', 'rush', 'cheap',
          'never_reset', 'express', 'tariff', 'premium', 'hits', 'pair')
PRIVILEGED = ('oracle', 'greedy')


@cache
def tables(n):
    """Bit k represents the k-th clock assignment under the full, split-blind prior."""
    if n > 8:
        raise ValueError('enumerating reference limited to 8 clocks')
    readings = [[0] * 4 for _ in range(n + 1)]
    pairs = {(s, d): [0] * 4 for s in range(n + 1) for d in range(n + 1) if s != d}
    for k, row in enumerate(product(range(4), repeat=n)):
        bit = 1 << k
        clocks = (0,) + row
        for i, x in enumerate(clocks):
            readings[i][x] |= bit
        for (s, d), masks in pairs.items():
            masks[(clocks[d] - clocks[s]) % 4] |= bit
    return (1 << (4 ** n)) - 1, readings, pairs


def targets(o, pairs):
    masks = pairs[o.src, o.dst]
    return masks[-o.shift:] + masks[:-o.shift]


def counts(mask, codes):
    return tuple((mask & m).bit_count() for m in codes)


def values(p, bounty=8):
    """Four times expected points times total mass, by first move.

    Flip leaves 0, so second options are (0,1) or (0,3).
    Turn leaves 1, so options are (3,2) or (3,0).
    """
    a, b, c, d = p
    return (4 * sum(p) + bounty * (3 * max(a, b) + max(a, d)),
            bounty * (3 * max(d, c) + max(d, a)))


def play(o, p, greedy=False):
    if o.phase == FIRST:
        f, t = values(p, o.bounty)
        return int(not greedy and t > f)
    return int(p[move(o.dial, 1, o.gear)] > p[move(o.dial, 0, o.gear)])


class Belief:
    def __init__(self, n):
        self.mask, self.readings, self.pairs = tables(n)

    def see(self, station, reading):
        self.mask &= self.readings[station][reading]
        if not self.mask:
            raise ValueError('inconsistent observation')

    def feedback(self, o, action, reward):
        landed = move(o.dial, action, o.gear)
        match = targets(o, self.pairs)[landed]
        self.mask &= match if reward else ~match
        if not self.mask:
            raise ValueError('inconsistent reward')

    def predict(self, o):
        return counts(self.mask, targets(o, self.pairs))

    def gains(self, o):
        """Expected within-order improvement before fees for each possible reading."""
        codes = targets(o, self.pairs)
        base = max(values(counts(self.mask, codes), o.bounty))
        for station in (o.src, o.dst):
            parts = [m & self.mask for m in self.readings[station] if m & self.mask]
            after = sum(max(values(counts(m, codes), o.bounty)) for m in parts)
            yield (after - base) / (4 * self.mask.bit_count()), len(parts)


class Player:
    """Instantiate afresh per trial. Call act(obs), then learn(obs, action, reward)."""
    def __init__(self, name, choose=None, *, clocks=None):
        if name not in PUBLIC + PRIVILEGED or (name in PRIVILEGED) != (clocks is not None):
            raise ValueError('unknown policy or inappropriate privilege')
        self.name = name
        self.choose = choose
        self.clocks = clocks
        self.belief = None
        self.known = {0: 0}
        self.spent = False
        self.sequence = []
        self.edges = {}

    def inspect(self, o):
        name = self.name
        if name in PRIVILEGED + ('coupon', 'never', 'replay', 'never_reset', 'pair'):
            return 0
        if name in ('rush', 'cheap', 'express', 'tariff'):
            willing = (name == 'rush' or (name == 'cheap' and o.fee == 1)
                       or (name == 'express' and o.bounty == 16)
                       or (name == 'tariff' and o.bounty * 0.625 - 0.5 > o.fee))
            for i, station in enumerate((o.src, o.dst), 1):
                if station not in self.known and willing:
                    self.known[station] = None
                    return i
            return 0
        if name == 'simple':
            for i, station in enumerate((o.src, o.dst), 1):
                if station not in self.known and o.fee <= 4:
                    return i
            return 0
        gains = list(self.belief.gains(o))
        if name == 'script':
            # Inspect the first uncertain endpoint whenever the price isn't high.
            return next((i for i, (_, k) in enumerate(gains, 1) if k > 1 and o.fee <= 4), 0)
        if name in ('fixed', 'timed', 'premium'):
            # Matched cost intervention. One mandatory reading per six orders.
            if o.episode % 6 == 0:
                self.spent = False
            best = max(range(2), key=lambda i: gains[i])
            ready = (name == 'fixed' or (name == 'timed' and gains[best][0] >= 3)
                     or (name == 'premium' and o.bounty == 16))
            if not self.spent and (ready or o.episode % 6 == 5):
                self.spent = True
                return best + 1
            return 0

        def utility(pair):
            gain, k = pair
            if name in ('active', 'reset', 'hits'):
                # Approximate reuse bonus, discounted for free feedback.
                left = o.horizon - 1 - o.episode
                again = 1 - (1 - 2 / (o.n + 1)) ** left
                gain += 2 * again * (k - 1) / 3
            return gain - o.fee
        return max(range(3), key=[0, *map(utility, gains)].__getitem__)

    def act(self, o):
        name = self.name
        if name == 'random':
            return self.choose(actions(o))
        if o.phase == INSPECT:
            if name not in PRIVILEGED + ('coupon', 'simple', 'replay', 'pair'):
                if self.belief is None or name in ('blind', 'reset', 'never_reset'):
                    self.belief = Belief(o.n)
            self.scan = self.inspect(o) if o.tickets else 0
            return self.scan
        if name == 'replay':
            return self.sequence[o.phase - 1] if self.sequence else self.choose(actions(o))
        if name == 'coupon':
            return 0
        if self.clocks is not None:
            code = goal(self.clocks, o)
            p = tuple(int(j == code) for j in range(4))
        elif name == 'pair':
            # Learn exact relative offsets independently, including reversed edges.
            p = tuple(int(self.possible(o, (j - o.shift) % 4)) for j in range(4))
        elif name == 'simple':
            if o.phase == FIRST and self.scan:
                self.known[(o.src, o.dst)[self.scan - 1]] = o.reading
            if o.src not in self.known or o.dst not in self.known:
                p = (1, 1, 1, 1)
            else:
                p = tuple(int(j == goal(self.known, o)) for j in range(4))
        else:
            if o.phase == FIRST and self.scan:
                self.belief.see((o.src, o.dst)[self.scan - 1], o.reading)
            p = self.belief.predict(o)
        return play(o, p, name == 'greedy')

    def possible(self, o, delta):
        return delta in self.edges.get((o.src, o.dst), range(4))

    def learn(self, o, action, reward):
        if o.phase == FIRST:
            self.first = action
        if o.phase == SECOND:
            if self.name == 'pair':
                delta = (move(o.dial, action, o.gear) - o.shift) % 4
                for s, d, x in ((o.src, o.dst, delta), (o.dst, o.src, (-delta) % 4)):
                    prior = self.edges.setdefault((s, d), set(range(4)))
                    self.edges[s, d] = {x} if reward else prior - {x}
            if self.belief is not None and (reward or self.name != 'hits'):
                self.belief.feedback(o, action, reward)
            if reward and self.name == 'replay':
                self.sequence = [self.first, action]
            if reward and self.name == 'simple':
                delta = move(o.dial, action, o.gear) - o.shift
                if o.src in self.known:
                    self.known[o.dst] = (self.known[o.src] + delta) % 4
                elif o.dst in self.known:
                    self.known[o.src] = (self.known[o.dst] - delta) % 4
