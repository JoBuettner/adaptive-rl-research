"""Generate an offline step-through comparison of actual training traces."""

import csv
import json
from pathlib import Path

from mechanism.generator import Config, generate
from mechanism.reference.simulator import initialize, step
from mechanism.study import play


def frames(w, actions):
    s = initialize(w)
    data = []
    for a in [None, *actions]:
        if a is not None:
            s = step(w, s, a)[0]
        data.append([a, list(s.bits), list(s.damaged), s.steps, s.resets, s.terminal])
    return data


def render():
    here = Path(__file__).parent
    with (here.parent / "results/mechanism/adaptation.csv").open() as f:
        traces = {
            (r["task"], int(r["code"]), r["agent"] + r["seed"]): list(
                map(int, r["actions"].split())
            )
            for r in csv.DictReader(f)
            if r["condition"] == "base"
            and r["memory"] == "carry"
            and r["task"] != "transfer"
        }
    output = {}
    for task in ("tiny", "recovery"):
        d = task == "recovery"
        for code in range(4):
            w = generate(
                Config(1, 7 if d else 5, int(d), d, permute=False), 0, codes=[code]
            ).world
            paths = {
                name: frames(w, play(w, name)[-1]) for name in ("fixed", "adaptive")
            }
            paths.update(
                {
                    name: frames(w, actions)
                    for (t, k, name), actions in traces.items()
                    if (t, k) == (task, code)
                }
            )
            output[task + str(code)] = paths
    return (
        (here / "viewer.html")
        .read_text()
        .replace("/*TRACES*/", json.dumps(output, separators=(",", ":")))
    )


if __name__ == "__main__":
    print(render())
