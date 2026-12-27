"""Public loop, reference injection and exhaustive trace mode."""
from random import Random
from typing import NamedTuple

from .agents import PRIVILEGED, Player
from .env import INSPECT, Trial, draw, goal


class Record(NamedTuple):
    scores: tuple
    scans: str
    moves: str

    @property
    def total(self):
        return sum(self.scores)


def interact(world, player, trace=False):
    trial = Trial(world)
    scores, scans, moves = [], [], []
    reward = 0
    while trial.obs is not None:
        obs = trial.obs
        action = player.act(obs)
        step = trial.step(action)
        player.learn(obs, action, step.reward)
        reward += step.reward
        if obs.phase == INSPECT:
            scans.append(str(action))
        else:
            moves.append(str(action))
        if trace:
            print(obs, 'action', action, 'reward', step.reward)
        if step.episode_end:
            scores.append(reward)
            if trace:
                print('target', goal(world.clocks, obs), 'net', reward)
            reward = 0
    return Record(tuple(scores), ''.join(scans), ''.join(moves))


def run(world, name, policy_key, trace=False):
    privileged = {'clocks': world.clocks} if name in PRIVILEGED else {}
    player = Player(name, Random('agent/' + policy_key).choice, **privileged)
    return interact(world, player, trace)


if __name__ == '__main__':
    world = draw(4, 5, 'even', 'demo')
    print('Evaluator only, clocks:', world.clocks)
    print(run(world, 'active', 'demo', trace=True))
