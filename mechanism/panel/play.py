"""Public policy runner and action labels for instrument-panel trajectories."""

from dataclasses import dataclass

from mechanism.panel.core import initialize, observe, step


@dataclass(frozen=True)
class Event:
    episode: int
    steps_left: int
    action: int
    reading: int
    reward: int
    boundary: bool


def play(t, policy, **kwargs):
    s = initialize(t)
    agent = policy(observe(t, s), **kwargs)
    a = next(agent)
    events = []
    while True:
        nxt, r, end, done = step(t, s, a)
        events.append(Event(s.episode, s.machine.steps, a, nxt.last_reading, r, end))
        if done:
            return events
        s = nxt
        a = agent.send(observe(t, s))


def label(pair):
    return "".join(chr(65 + i) if i < 26 else f"[{i}]" for i in pair)


def describe(edges, action):
    site, mode = divmod(action, 3)
    if site < 2:
        return f"SET {'XY'[site]}={mode}"
    if site == len(edges) + 3:
        return "RESET"
    if site == len(edges) + 2:
        return "PRODUCE"
    return "READ " + label(edges[site - 2])
