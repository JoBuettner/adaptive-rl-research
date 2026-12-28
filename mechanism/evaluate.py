"""Evaluate a checkpoint on the complete small calibration census or a seeded sample."""

import argparse
import json
from itertools import product
from pathlib import Path

import jax
import numpy as np

from mechanism.generator import generate
from mechanism.simulator import device, pack
from mechanism.training.checkpoint import load
from mechanism.training.data import canonical
from mechanism.training.ppo import rollout


def census(c, split="iid"):
    if c.stages > 4:
        raise ValueError("use a sample above four stages")
    return [
        generate(c, 30000 + i, codes=codes)
        for i, codes in enumerate(product(range(4), repeat=c.stages))
        if split == "iid"
        or sum(k.bit_count() for k in codes) % 2 == int(split == "odd")
    ]


def evaluate(path, mode="carry", samples=0):
    c, cfg, state, key, _, _ = load(path)
    cases = [generate(c, 30000 + i) for i in range(samples)] if samples else census(c)
    w = pack([canonical(i.world) for i in cases])
    traj = jax.device_get(
        jax.jit(
            lambda state, w: rollout(
                state, w, key, c.horizon, cfg.width, greedy=True, memory=mode
            )
        )(state, w)
    )
    records = []
    for j, case in enumerate(cases):
        acts = traj.action[:, j][traj.valid[:, j]]
        records.append(
            {
                "code": [v for _, v in case.signature],
                "win": int(traj.reward[:, j].sum()),
                "actions": acts.tolist(),
            }
        )
    return {"success": float(np.mean([r["win"] for r in records])), "rows": records}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--memory", choices=("carry", "reset", "erase"), default="carry")
    p.add_argument("--samples", type=int, default=0)
    a = p.parse_args()
    with jax.default_device(device(a.device)):
        print(json.dumps(evaluate(a.checkpoint, a.memory, a.samples), indent=2))
