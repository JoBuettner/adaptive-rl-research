"""Interventions and a frozen empirical shortcut trained only on public outcomes."""
from itertools import product
from random import Random

from .agents import Belief, Player, play
from .env import INSPECT, SECOND, Order, Trial, World, draw, goal, move
from .run import interact


def assignments(n, split):
    for row in product(range(4), repeat=n):
        if sum(row) % 2 == int(split == 'odd'):
            yield (0,) + row


def instance(clocks, key):
    # A census fixes clocks, independently sampling each instance's order tape.
    return World(clocks, draw(len(clocks) - 1, 12, 'even', key).orders)


class Histogram:
    """Learn a context prior from random public actions. Freeze before evaluation."""
    def __init__(self, choose=None, counts=None):
        self.choose = choose
        self.counts = {} if counts is None else counts

    def act(self, o):
        if o.phase == INSPECT:
            return 0
        if self.choose:
            return self.choose((0, 1))
        p = self.counts.get((o.src, o.dst), (1,) * 4)
        return play(o, p[-o.shift:] + p[:-o.shift])

    def learn(self, o, action, reward):
        # On positive gear the four equiprobable commands cover the dial once.
        if self.choose and o.phase == SECOND and reward and o.gear == 1:
            delta = (move(o.dial, action, o.gear) - o.shift) % 4
            self.counts.setdefault((o.src, o.dst), [1] * 4)[delta] += 1


def fit(n, seed):
    counts = {}
    for j, clocks in enumerate(assignments(n, 'even')):
        key = f'fit/{n}/{seed}/{j}'
        interact(instance(clocks, key), Histogram(Random('agent/' + key).choice, counts))
    return {pair: tuple(hist) for pair, hist in counts.items()}


class Forced(Player):
    """Override only the initial inspection. Use the same continuation thereafter."""
    def __init__(self, first_scan):
        super().__init__('active')
        self.first_scan = first_scan

    def inspect(self, o):
        return self.first_scan if not o.episode else super().inspect(o)


class Monitor(Player):
    """Count novel unscanned pairs exactly inferred before this order."""
    def __init__(self):
        super().__init__('active')
        self.visited = set()
        self.novel = self.certain = 0

    def act(self, o):
        a = super().act(o)
        if o.phase == INSPECT:
            edge = tuple(sorted((o.src, o.dst)))
            if edge not in self.visited:
                self.novel += 1
                self.certain += sum(bool(x) for x in self.belief.predict(o)) == 1
                self.visited.add(edge)
        return a


def triangle(clocks, linked):
    """Two FF experiences and a prediction. No selection on hits, no inspection."""
    n = len(clocks) - 1
    # 1->0 and 0->2 compose. Replacing the first with 1->3 breaks the path.
    orders = (Order(1, 0 if linked else 3, 0, 1, 1), Order(0, 2, 0, 1, 1),
              Order(1, 2, 0, 1, 1))
    trial = Trial(World(clocks, orders))
    belief = Belief(n)
    hits = 0
    for _ in range(2):
        trial.step(0)
        obs = trial.step(0).obs
        outcome = trial.step(0)
        belief.feedback(obs, 0, outcome.reward)
        hits += bool(outcome.reward)
    p = belief.predict(trial.obs)
    # Fractional top-1 accuracy for uniform tie breaking, and multiclass Brier.
    target = goal(clocks, trial.obs)
    accuracy = int(p[target] == max(p)) / p.count(max(p))
    brier = sum((x / sum(p) - int(i == target)) ** 2 for i, x in enumerate(p))
    return accuracy, brier, hits
