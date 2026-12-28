"""Small learnability check using the ordinary CLI and recorded exact reference masks."""

import argparse
import csv
import json
import subprocess
import sys
import tomllib
from pathlib import Path

from mechanism.panel.core import Config, generate
from mechanism.panel.frontier import METHODS
from mechanism.panel.prior import assignments
from mechanism.panel.results import paired, read
from mechanism.types import trigger

PRESET = Path("configs/panel/path_6x15.toml")
SAMPLES = 1024


def mask(scores):
    return hex(sum(int(v) << i for i, v in enumerate(scores)))


def controls(c):
    records = read(Path("results/adaptation/frontier/replay.csv"))
    lookup = {(r["orientation"], r["method"]): int(r["mask"], 16) for r in records}
    gates = {ops: i for i, ops in enumerate(assignments(c.sensors, True, c.anchors))}
    arms = {name: [] for name in METHODS}
    for i in range(SAMPLES):
        t = generate(c, 81000 + i)
        stem = "".join(str(int(x > y)) for x, y in t.edges)
        ops = tuple(r.op for r in t.worlds[0].rules[2:-1])
        index = int("".join(map(str, t.settings)), 2) * len(gates) + gates[ops]
        for name in METHODS:
            arms[name].append((lookup[stem, name] >> index) & 1)
    return {k: mask(v) for k, v in arms.items()}


def study(root, out):
    c = Config(**tomllib.loads(PRESET.read_text()))
    refs = controls(c)
    rows = []
    for seed in range(101, 109):
        folder = root / str(seed)
        args = [
            sys.executable,
            "-m",
            "mechanism.panel.run",
            "--device",
            "cpu",
            "--samples",
            str(SAMPLES),
        ]
        for name, options in [
            (
                "carry",
                [
                    "--config",
                    str(PRESET),
                    "--seed",
                    str(seed),
                    "--split",
                    "redraw",
                    "--updates",
                    "4000",
                ],
            ),
            (
                "erase",
                [
                    "--resume",
                    str(folder / "carry"),
                    "--updates",
                    "0",
                    "--memory",
                    "erase",
                ],
            ),
        ]:
            dest = folder / name
            if not (dest / "report.json").exists():
                subprocess.run(
                    [*args, *options, "--out", str(dest)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            r = json.loads((dest / "report.json").read_text())
            assert (
                r["updates"] == 4000
                and r["memory"] == name
                and r["train_split"] == "redraw"
            )
            traces = json.loads((dest / "traces.json").read_text())
            actions = traces["actions"]
            assert len(actions) == SAMPLES
            rows.append(
                {
                    "seed": seed,
                    "condition": name,
                    "draws": SAMPLES,
                    "first_500": r["curve"][0]["score"] if r["curve"] else "",
                    "last_500": r["curve"][-1]["score"] if r["curve"] else "",
                    "train_steps": r["train_steps"],
                    "eval_steps": r["eval_steps"],
                    "resets": r["physical_resets"],
                    "seconds": r["total_s"],
                    "peak_kib": r["peak_kib"],
                    "readings": sum(
                        a % 3 == 2 and a != trigger(2 + c.sensors)
                        for t in actions
                        for a in t
                    ),
                    "gru": mask(w[0] for w in traces["wins"]),
                    **refs,
                }
            )
        print(seed, flush=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(path):
    import numpy as np

    rows = read(path)

    def values(condition, name):
        return np.array(
            [
                [(int(r[name], 16) >> i) & 1 for i in range(SAMPLES)]
                for r in rows
                if r["condition"] == condition
            ]
        )

    carry = values("carry", "gru")
    assert carry.shape == (8, SAMPLES)
    for name in ("erase", *METHODS):
        scores = values("erase", "gru") if name == "erase" else values("carry", name)
        diff = carry - scores
        print(
            name,
            carry.mean(),
            scores.mean(),
            paired(diff.mean(1), 2.365)[1],
            paired(diff.mean(0), 1.96)[1],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.root:
        study(args.root, args.out)
    summarize(args.out)
