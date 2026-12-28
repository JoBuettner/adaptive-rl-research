"""Audit the evidence left by any one-order, zero-retry policy on an IID panel."""

import argparse
import csv
import json
import tomllib
from pathlib import Path
from statistics import mean

from mechanism.panel.core import Config, generate, initialize, observe
from mechanism.panel.play import play
from mechanism.panel.prior import Prior, controller, deploy
from mechanism.panel.results import read
from mechanism.types import trigger


def audit(initial, events, *, mixed=True, anchors=None):
    """Count hypotheses from public events only, ignoring delivery feedback.

    Allow a decoder to take over immediately after the final reading (at time
    zero if none). All previous costs stand. There is no intervening feedback
    between that point and the end, for policies with no private information.
    """
    if initial.episodes != 1 or initial.machine.state.resets:
        raise ValueError("use one order and zero retries")
    prior = Prior(initial.edges, mixed, anchors)
    belief = prior.all
    targets = prior.targets(initial.order)
    dials = [0, 0]
    position = 0
    left = initial.machine.state.steps
    reads = predictable = used = chosen = 0
    for event in events:
        site, mode = divmod(event.action, 3)
        if site < 2:
            dials[site] = mode
            continue
        xy = 2 * dials[0] + dials[1]
        if event.action == trigger(2 + len(initial.edges)):
            chosen = (belief & targets[xy]).bit_count()
            break
        reads += 1
        used |= 1 << (site - 2)
        position, left = xy, event.steps_left - 1
        yes = belief & prior.queries[4 * (site - 2) + xy]
        predictable += yes in (0, belief)
        belief = yes if event.reading else belief ^ yes
        if not belief:
            raise ValueError("readings incompatible with the public prior")
    feasible = deploy(belief, targets, position, left)[0] if left else 0
    free = max((belief & t).bit_count() for t in targets)
    assert 0 <= chosen <= feasible <= free <= belief.bit_count()
    return {
        "reads": reads,
        "predictable": predictable,
        "sensors": used,
        "left": left,
        "compatible": belief.bit_count(),
        "chosen": chosen,
        "feasible": feasible,
        "free": free,
    }


def replay(actions):
    def policy(obs):
        for a in actions:
            if not obs.machine.mask[a]:
                raise ValueError("illegal action in replay")
            obs = yield a

    return policy


def study(root, out):
    """Read the M21 action logs and compare with greedy on the same IID draws."""
    from mechanism.panel.fit_path import PRESET, SAMPLES

    c = Config(**tomllib.loads(PRESET.read_text()))
    trials = [generate(c, 81000 + i) for i in range(SAMPLES)]
    rows = []
    for model in ["greedy", *range(101, 109)]:
        if model != "greedy":
            traces = json.loads((root / str(model) / "carry/traces.json").read_text())
            assert len(traces["actions"]) == len(traces["wins"]) == SAMPLES
        for i, t in enumerate(trials):
            if model == "greedy":
                events = play(t, controller, mode="greedy", anchors=c.anchors)
            else:
                actions = traces["actions"][i]
                events = play(t, replay(actions))
                assert len(events) == len(actions)
                assert [events[-1].reward] == traces["wins"][i]
            result = audit(observe(t, initialize(t)), events, anchors=c.anchors)
            rows.append(dict(model=model, draw=i, win=events[-1].reward, **result))
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(path):
    rows = read(path)
    print("model win reads predictable middle chosen feasible free")
    for model in ["greedy", *map(str, range(101, 109)), "all_gru"]:
        group = [
            r
            for r in rows
            if (r["model"] != "greedy" if model == "all_gru" else r["model"] == model)
        ]
        values = [
            mean(int(r[k]) for r in group) for k in ("win", "reads", "predictable")
        ]
        values.append(mean(bool(int(r["sensors"]) & 4) for r in group))
        for key in ("chosen", "feasible", "free"):
            values.append(mean(int(r[key]) / int(r["compatible"]) for r in group))
        print(model, *(f"{v:.5f}" for v in values))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, help="M21 checkpoint folder")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.root:
        study(args.root, args.out)
    summarize(args.out)
