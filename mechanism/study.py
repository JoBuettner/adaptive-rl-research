"""Development comparison. Print CSV for independent reanalysis."""

import csv
import sys

from mechanism.agents.public import policy
from mechanism.generator import Config, generate
from mechanism.reference.simulator import initialize, observe, step


def play(w, name, policy_seed=0, witness=()):
    s = initialize(w)
    agent = (
        iter(witness) if name == "oracle" else policy(name, observe(w, s), policy_seed)
    )
    a = next(agent, None)
    trace = []
    while a is not None:
        trace.append(a)
        s, _, done, timeout = step(w, s, a)
        if done or timeout:
            break
        if name == "oracle":
            a = next(agent, None)
        else:
            try:
                a = agent.send(observe(w, s))
            except StopIteration:
                break
    return int(s.terminal), len(trace), w.resets - s.resets, trace


def study():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["stages", "destructive", "seed", "policy", "win", "actions", "resets"]
    )
    for n in (1, 2, 4):
        for d in (False, True):
            c = Config(n, (6 * n + 1 if d else 5 * n), int(d), d)
            for i in range(128):
                inst = generate(c, i)
                for name in (
                    "random",
                    "sweep",
                    "forget",
                    "memory",
                    "fixed",
                    "entropy",
                    "adaptive",
                    "oracle",
                ):
                    result = play(inst.world, name, 9000 + i, inst.witness)
                    writer.writerow([n, int(d), i, name, *result[:3]])


if __name__ == "__main__":
    study()
