"""M8. How much evidence transfers across different orders under sparse PPO?"""

import argparse
import csv
import json
import resource
from dataclasses import replace
from functools import partial
from itertools import permutations, product
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from mechanism.panel import device
from mechanism.panel.core import Config, build, generate
from mechanism.panel.orders import evaluate
from mechanism.panel.prior import assignments
from mechanism.panel.run import greedy
from mechanism.simulator import device as select_device
from mechanism.training.checkpoint import save
from mechanism.training.ppo import Settings, trainer
from mechanism.training.ppo import initialize as init_policy

TASKS = {
    "clean": Config(4, 6, 3),
    "anchor": Config(4, 6, 3, mixed=True, anchors=1),
    "tree": Config(4, 6, 3, mixed=True, anchors=1),
    "large": Config(8, 12, 6, mixed=True, anchors=1),
}
SEEDS = range(201, 213)


def trials(task, train=False):
    c = TASKS[task]
    if task in ("tree", "large"):
        return [
            generate(c, i)
            for i in (range(80000, 80512) if train else range(82000, 82256))
        ]
    edges = ((0, 1), (1, 2), (2, 3))
    return [
        build(c, edges, orders, bits, ops)
        for bits in product(range(2), repeat=4)
        for ops in assignments(3, c.mixed, c.anchors)
        for orders in permutations(((0, 2), (0, 3), (1, 3)))
    ]


def relabel(t):
    # This is a label isomorphism: the same physical actions solve the new trial.
    n = len(t.settings)

    def flip(pairs):
        return tuple((n - 1 - i, n - 1 - j) for i, j in pairs)

    return replace(
        t, edges=flip(t.edges), orders=flip(t.orders), settings=t.settings[::-1]
    )


def encode(scores):
    """One integer bit mask per episode in trial order."""
    return [
        hex(int.from_bytes(np.packbits(x, bitorder="little").tobytes(), "little"))
        for x in scores.T
    ]


def run(root, task, agent, seeds=SEEDS, chunk=500, blocks=8, *, redraw=False):
    c = TASKS[task]
    cfg = Settings(agent=agent)
    w = device.pack(trials(task, True))
    test = trials(task)
    template = init_policy(cfg, w, protocol=device)
    fit = trainer(
        cfg,
        c.episodes * c.horizon,
        protocol=device,
        resample=partial(device.redraw, c) if redraw else None,
    )
    split = ("redraw_transfer_" if redraw else "transfer_") + task
    for seed in seeds:
        folder = root / f"{task}-{agent}-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "run.json"
        if path.exists():
            meta = json.loads((folder / "settings.json").read_text())
            if (
                meta["split"] != split
                or json.loads(path.read_text())["updates"] != chunk * blocks
            ):
                raise ValueError(f"mismatched run in {folder}")
            continue
        tic = perf_counter()
        settings = replace(cfg, seed=seed)
        state = template.replace(
            params=init_policy(settings, w, protocol=device).params
        )
        key = jax.random.PRNGKey(10000 + seed)
        curve = []
        for i in range(blocks):
            start = perf_counter()
            state, key, (scores, steps, resets) = jax.block_until_ready(
                fit(state, key, w, chunk)
            )
            elapsed = perf_counter() - start
            if int(resets.sum()) or not np.isfinite(np.asarray(scores)).all():
                raise ArithmeticError(folder)
            curve.append(
                {
                    "updates": (i + 1) * chunk,
                    "steps": int(steps.sum()),
                    "wins": int(scores.sum() * cfg.batch),
                    "seconds": round(elapsed, 4),
                }
            )
        if not all(np.isfinite(p).all() for p in jax.tree.leaves(state.params)):
            raise ArithmeticError(folder)

        rows = []
        for condition in (
            ("carry", "episode", "relabel")
            if task in ("clean", "anchor")
            else ("carry", "episode")
        ):
            change = condition == "relabel"
            data = list(map(relabel, test)) if change else test
            rewards, actions = greedy(
                state, c, cfg, data, "carry" if change else condition
            )
            rows.append(
                {
                    "condition": condition,
                    "draws": len(test),
                    "steps": sum(map(len, actions)),
                    "probes": sum(
                        a % 3 == 2 and a // 3 < c.sensors + 2
                        for trace in actions
                        for a in trace
                    ),
                    "masks": " ".join(encode(rewards)),
                }
            )
        save(folder, c, settings, state, key, blocks * chunk, split)
        result = {
            "updates": blocks * chunk,
            "curve": curve,
            "rows": rows,
            "wall_s": round(perf_counter() - tic, 4),
            "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        tmp = folder / "partial.json"
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        print(folder, round(float(scores.mean()), 4), result["wall_s"], flush=True)


def collect(root, out, *, tasks=TASKS, agents=("gru", "mlp")):
    out.mkdir(exist_ok=True, parents=True)
    for key in ("curve", "rows"):
        writer = None
        with (out / f"{key}.csv").open("w") as f:
            for task in tasks:
                for agent in agents:
                    for seed in SEEDS:
                        obj = json.loads(
                            (root / f"{task}-{agent}-{seed}" / "run.json").read_text()
                        )
                        assert obj["updates"] == 4000
                        for r in obj[key]:
                            row = {"task": task, "agent": agent, "seed": seed, **r}
                            if key == "curve":
                                row.update(
                                    wall_s=obj["wall_s"], peak_kib=obj["peak_kib"]
                                )
                            if writer is None:
                                writer = csv.DictWriter(
                                    f, fieldnames=row, lineterminator="\n"
                                )
                                writer.writeheader()
                            writer.writerow(row)
    with (out / "controls.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["task", "trial", "none", "fixed", "skip", "greedy", "fresh"])
        for task in tasks:
            c = TASKS[task]
            for i, t in enumerate(trials(task)):
                writer.writerow(
                    [
                        task,
                        i,
                        *(
                            evaluate(t, c, m, i)[0]
                            for m in ("none", "fixed", "skip", "greedy", "fresh")
                        ),
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--redraw", action="store_true")
    args = p.parse_args()
    with jax.default_device(select_device(args.device)):
        if args.smoke:
            run(
                args.root,
                "tree" if args.redraw else "anchor",
                "gru",
                (0,),
                2,
                1,
                redraw=args.redraw,
            )
        elif args.redraw:
            for task in ("tree", "large"):
                run(args.root, task, "gru", redraw=True)
            if args.out:
                collect(args.root, args.out, tasks=("tree", "large"), agents=("gru",))
        else:
            for task in TASKS:
                for agent in ("gru", "mlp"):
                    run(args.root, task, agent)
            if args.out:
                collect(args.root, args.out)
