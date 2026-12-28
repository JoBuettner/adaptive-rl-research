"""Diagnose memorization of finite world banks using frozen PPO checkpoints."""

import argparse
import csv
import json
import resource
from dataclasses import replace as changed
from pathlib import Path
from statistics import mean
from time import perf_counter

import jax
import numpy as np

from mechanism.panel.core import build, generate
from mechanism.panel.results import decode, paired, read
from mechanism.panel.run import greedy, load
from mechanism.panel.transfer import SEEDS, TASKS, encode, trials


def variants(task):
    """Preserve each layout, order sequence and deadline when changing the rules."""
    c = TASKS[task]
    original = trials(task, train=True)

    def replace(t, source, bits):
        ops = [r.op for r in source.worlds[0].rules[2:-1]]
        return build(c, t.edges, t.orders, bits, ops)

    redraw = []
    for i, t in enumerate(original):
        source = generate(c, 400000 + i)
        redraw.append(replace(t, source, source.settings))
    return {
        "train": original,
        "new_rules": redraw,
        "flipped": [replace(t, t, [1 - v for v in t.settings]) for t in original],
        "eval": trials(task),
    }


def instruments(task):
    """Diagnostic only. Supply readings from an unrelated hidden system."""
    c = TASKS[task]
    ordinary = trials(task)
    swapped, first = [], []
    for i, t in enumerate(ordinary):
        source = generate(c, 410000 + i)
        ops = [r.op for r in source.worlds[0].rules[2:-1]]
        separate = build(c, t.edges, t.orders, source.settings, ops)
        worlds = tuple(
            changed(w, rules=alt.rules[:-1] + w.rules[-1:])
            for w, alt in zip(t.worlds, separate.worlds, strict=True)
        )
        swapped.append(changed(t, worlds=worlds))
        first.append(changed(t, worlds=worlds[:1] + t.worlds[1:]))
    return {"eval": ordinary, "unrelated": swapped, "first_only": first}


def audit(
    root,
    out,
    *,
    tasks=("tree", "large"),
    agents=("gru", "mlp"),
    seeds=SEEDS,
    source=variants,
):
    rows = []
    for task in tasks:
        blocks = source(task)
        bank = [t for block in blocks.values() for t in block]
        for agent in agents:
            for seed in seeds:
                start = perf_counter()
                folder = root / f"{task}-{agent}-{seed}"
                c, cfg, state, _, _, _ = load(folder)
                assert c == TASKS[task] and seed == cfg.seed and agent == cfg.agent
                scores, traces = greedy(state, c, cfg, bank, "carry")
                ref = json.loads((folder / "run.json").read_text())
                offset = 0
                for name, cases in blocks.items():
                    part = slice(offset, offset + len(cases))
                    masks = " ".join(encode(scores[part]))
                    if name == "eval":
                        row = next(r for r in ref["rows"] if r["condition"] == "carry")
                        assert row["masks"] == masks
                    rows.append(
                        {
                            "task": task,
                            "agent": agent,
                            "seed": seed,
                            "condition": name,
                            "draws": len(cases),
                            "steps": sum(map(len, traces[part])),
                            "masks": masks,
                        }
                    )
                    offset += len(cases)
                print(folder.name, round(perf_counter() - start, 3), flush=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Peak KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def summarize(path):
    data = read(path)
    for task, agent in sorted({(r["task"], r["agent"]) for r in data}):
        rows = [r for r in data if r["task"] == task and r["agent"] == agent]
        groups = {}
        for r in rows:
            groups.setdefault(r["condition"], {})[int(r["seed"])] = decode(r)
        if "train" in groups:
            ref = "train"
            contrasts = [("new_rules", None), ("flipped", None)]
        else:
            ref = "eval"
            contrasts = [("unrelated", 0), ("unrelated", None), ("first_only", 1)]
        for k, episode in contrasts:
            arrays = [np.array([groups[key][s] for s in SEEDS]) for key in (ref, k)]
            train, test = [
                a.sum(-1) if episode is None else a[:, :, episode] for a in arrays
            ]
            delta = train - test
            print(
                task,
                agent,
                k if episode is None else f"{k}-order-{episode + 1}",
                mean(train.mean(1)),
                mean(test.mean(1)),
                paired(delta.mean(1), 2.201)[1],
                paired(delta.mean(0), 1.96)[1],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--instruments",
        action="store_true",
        help="Swap the GRU evaluation readings only",
    )
    args = p.parse_args()
    if args.root:
        with jax.default_device(jax.devices("cpu")[0]):
            if args.instruments:
                audit(args.root, args.out, agents=("gru",), source=instruments)
            else:
                audit(args.root, args.out)
    summarize(args.out)
