"""Audit whether concatenating independent problems adds an inference requirement."""

import csv
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

from mechanism.generator import generate, stages
from mechanism.reference.simulator import initialize, observe, step
from mechanism.research.diagnose import ARMS, SEEDS, audit, cases


def snapshot(s, row):
    return tuple((s.bits[i], s.damaged[i]) for i in row)


def compile_traces(worlds, actions):
    """For deterministic traces enforce causality on every common prefix.

    The resulting policy has no access to the code, seed or world. Only local
    observation histories and actions occur in its keys and values.
    """
    table = {}
    for code, seq in actions.items():
        w = worlds[code]
        s = initialize(w)
        history = ()
        for a in seq:
            history += (snapshot(s, range(5)),)
            if table.setdefault(history, a) != a:
                raise ValueError("two different actions for one public history")
            s = step(w, s, a)[0]
    return table


def schedule(o, table):
    """Delegate five actions to each local controller, using public wires."""
    for row in stages(o):
        history = ()
        for _ in range(5):
            history += (snapshot(o.state, row),)
            i, mode = divmod(table[history], 3)
            o = yield 3 * row[i] + mode
            if o.state.bits[row[-1]]:
                break
        else:
            return


def replay(w, table):
    s = initialize(w)
    policy = schedule(observe(w, s), table)
    a = next(policy)
    while True:
        s = step(w, s, a)[0]
        if s.terminal or s.steps == 0:
            return int(s.terminal)
        try:
            a = policy.send(observe(w, s))
        except StopIteration:
            return 0


def interval(xs):
    assert len(xs) == 8
    half = 2.365 * stdev(xs) / len(xs) ** 0.5
    return {
        "mean": mean(xs),
        "low": mean(xs) - half,
        "high": mean(xs) + half,
        "seeds": xs,
    }


def analyze(folder):
    traces, curves = defaultdict(dict), defaultdict(list)
    for name in ("fit", "trace"):
        with (folder / f"{name}.csv").open() as f:
            for r in csv.DictReader(f):
                key = (int(r["n"]), r["topology"], r["agent"], int(r["seed"]))
                if name == "fit":
                    curves[key].append(r)
                else:
                    assert r["code"] not in traces[key]
                    traces[key][r["code"]] = r

    scores = defaultdict(list)
    tables = {}
    elapsed = transitions = peak = 0
    for n, topology in ARMS:
        c, worlds = cases(n, topology)
        shuffled = [
            generate(
                replace(c, permute=True), 71000 + i, codes=list(map(int, code))
            ).world
            for i, code in enumerate(worlds)
        ]
        for agent in ("gru", "entity"):
            tag = f"{n}_{topology}_{agent}_"
            for seed in SEEDS:
                key = (n, topology, agent, seed)
                records, curve = traces[key], curves[key]
                assert worlds.keys() == records.keys()
                assert [int(r["updates"]) for r in curve] == list(range(250, 1501, 250))
                elapsed += float(curve[-1]["wall_s"])
                transitions += sum(int(r["steps"]) for r in curve)
                peak = max(peak, int(curve[-1]["peak_kib"]))
                actions = {}
                for code, row in records.items():
                    actions[code] = list(map(int, row["actions"].split()))
                    for name, value in audit(worlds[code], actions[code]).items():
                        assert row[name] == str(value)
                rows = list(records.values())
                wins = sum(int(r["win"]) for r in rows)
                assert wins == int(curve[-1]["greedy_correct"])
                for name in ("win", "complete", "probes", "redundant_sets"):
                    scores[tag + name].append(mean(int(r[name]) for r in rows))
                for reason in ("order", "setting"):
                    scores[tag + reason].append(
                        mean(r["failure"] == reason for r in rows)
                    )
                for label, block in (("initial", curve[0]), ("last", curve[-1])):
                    scores[tag + label + "_positive"].append(
                        int(block["positive_batches"]) / 250
                    )
                if agent == "gru":
                    if n == 1:
                        tables[seed] = compile_traces(worlds, actions), wins
                    table, local = tables[seed]
                    repeated = sum(replay(w, table) for w in shuffled)
                    assert repeated == local**n
                    scores[tag + "scheduled"].append(repeated / len(rows))
                    scores[tag + "delta"].append((repeated - wins) / len(rows))
    return {
        "fit_seconds": elapsed,
        "train_steps": transitions,
        "peak_kib": peak,
        "scores": {k: interval(xs) for k, xs in scores.items()},
    }


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
