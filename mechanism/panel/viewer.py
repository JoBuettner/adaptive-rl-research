"""Generate a self-contained lab using measured tables and scalar public replays."""

import csv
import json
from pathlib import Path

from mechanism.panel.demo import long_pair
from mechanism.panel.exact import Census, cases, readings
from mechanism.panel.play import describe, play

HERE = Path(__file__).parent
RESULTS = HERE.parents[1] / "results/adaptation"


def load(file):
    with (RESULTS / file).open() as f:
        return list(csv.DictReader(f))


def render():
    census = Census(True)
    panels = [
        {
            "abc": "".join(map(str, t.settings)),
            "ops": [r.op.name for r in t.worlds[0].rules[2:4]],
            "read": list(readings(t)),
        }
        for t in cases(True)
    ]
    curves = {}
    for row in load("panel/tiny.csv"):
        if row["mixed"] == "0":
            continue
        h = int(row["budget"])
        worlds = list(cases(True, h))
        summary = {"blind": int(row["blind"])}
        for name, options in (
            ("fixed", {"script": tuple(map(int, row["script"]))}),
            ("sensor_order", {"sensors": tuple(map(int, row["sensors"]))}),
            ("adaptive", {}),
        ):
            traces = [play(t, census.policy, **options) for t in worlds]
            wins = sum(trace[-1].reward for trace in traces)
            assert wins == int(row[name])
            summary[name] = wins
            summary[name + "_actions"] = [[e.action for e in trace] for trace in traces]
        curves[h] = summary
    examples = {"same": [], "novel": []}
    edges = ((0, 1), (1, 2), (2, 3))
    for r in load("transfer/example.csv"):
        if r["mode"] in examples and int(r["episode"]) < 2:
            examples[r["mode"]].append(
                [
                    int(r["episode"]),
                    describe(edges, int(r["action"])),
                    int(r["reading"]),
                ]
            )
    data = json.dumps(
        {"panels": panels, "curves": curves, "examples": examples, "long": long_pair()},
        separators=(",", ":"),
    )
    return (HERE / "lab.html").read_text().replace("/*DATA*/", data)


if __name__ == "__main__":
    print(render())
