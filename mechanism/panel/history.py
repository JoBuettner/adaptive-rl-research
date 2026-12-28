"""Which part of an earlier public history helps with a changed order?"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from mechanism.panel.core import build, initialize, step
from mechanism.panel.run import greedy, load
from mechanism.panel.transfer import SEEDS, TASKS, encode, run, trials

MODES = ("same", "novel", "irrelevant", "shared")


def labels(t):
    first, second = map(set, t.orders[:2])
    if len(first & second) != 1:
        raise ValueError("need exactly one common label")
    return (
        (second - first).pop(),
        (set(range(4)) - first - second).pop(),
        (first & second).pop(),
    )


def flip(c, t, i):
    """Replace the predecessor only. All subsequent hardware is the original."""
    bits = list(t.settings)
    bits[i] ^= 1
    ops = [r.op for r in t.worlds[0].rules[2:-1]]
    twin = build(c, t.edges, t.orders, bits, ops)
    return replace(
        t,
        worlds=twin.worlds[:1] + t.worlds[1:],
        witnesses=twin.witnesses[:1] + t.witnesses[1:],
    )


def variants(task):
    c = TASKS[task]
    for t in trials(task):
        if len(set(t.orders[0]) & set(t.orders[1])) == 1:
            yield t
            for i in labels(t):
                yield flip(c, t, i)


def history(t, trace):
    s = initialize(t)
    observations = []
    for a in trace:
        s, r, end, _ = step(t, s, a)
        observations.append((a, s.last_reading, r))
        if end:
            return tuple(observations)
    raise ValueError("incomplete order")


def available(truth, histories):
    """Maximum correct novel-bit predictions using only these observations."""
    groups = defaultdict(Counter)
    for bit, h in zip(truth, histories, strict=True):
        groups[h][bit] += 1
    return sum(max(counts.values()) for counts in groups.values()) / len(truth)


def diagnose(data, rewards, traces):
    scores = rewards[:, 1].reshape(-1, len(MODES))
    observations = [history(t, a) for t, a in zip(data, traces, strict=True)]
    original = observations[::4]
    new = observations[1::4]
    other = observations[2::4]
    truth = [t.settings[labels(t)[0]] for t in data[::4]]
    full = [(t.orders[:2], h) for t, h in zip(data[::4], original)]
    last = [(t.orders[1], h[-1]) for t, h in zip(data[::4], original)]
    same_last = np.array([a[-1] == b[-1] for a, b in zip(new, other)])
    delta = scores[:, 2] - scores[:, 1]
    matched_actions = [
        j
        for j, (a, b) in enumerate(zip(original, new))
        if a != b and a[-1] == b[-1] and [v[0] for v in a] == [v[0] for v in b]
    ]
    changed = sum(
        traces[j * 4][len(original[j])] != traces[j * 4 + 1][len(new[j])]
        for j in matched_actions
    )
    result = {
        "worlds": len(scores),
        "matched_actions": len(matched_actions),
        "changed_next": changed,
        "paired_delta": int((scores[:, 0] - scores[:, 1])[matched_actions].sum()),
        "masks": " ".join(encode(scores)),
        **{name: float(v.mean()) for name, v in zip(MODES, scores.T)},
        "delta": float(delta.mean()),
        "matched_last": int(same_last.sum()),
        "matched_difference": int(delta[same_last].sum()),
        "different_history": sum(a != b for a, b in zip(new, other)),
        "available": available(truth, full),
        "boundary": available(truth, last),
    }
    return result


def study(root, out, *, seeds=SEEDS, agents=("gru", "mlp")):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for task in ("clean", "anchor"):
        data = list(variants(task))
        for agent in agents:
            for seed in seeds:
                folder = root / f"{task}-{agent}-{seed}"
                c, cfg, state, _, updates, split = load(folder)
                assert (c, cfg.agent, cfg.seed, updates, split) == (
                    TASKS[task],
                    agent,
                    seed,
                    4000,
                    "transfer_" + task,
                )
                rewards, actions = greedy(state, c, cfg, data, "carry")
                if task == "clean" and agent == "gru" and seed == 201:
                    with (out / "example.csv").open("w") as f:
                        writer = csv.writer(f, lineterminator="\n")
                        writer.writerow(
                            ["mode", "episode", "step", "action", "reading", "reward"]
                        )
                        for j, mode in enumerate(MODES):
                            idx = 4 * 38 + j
                            s = initialize(data[idx])
                            for clock, a in enumerate(actions[idx], 1):
                                episode = s.episode
                                s, r, _, _ = step(data[idx], s, a)
                                writer.writerow(
                                    [mode, episode, clock, a, s.last_reading, r]
                                )
                row = diagnose(data, rewards, actions)
                erased, _ = greedy(state, c, cfg, data[::4], "episode")
                row["erased"] = float(erased[:, 1].mean())
                if agent == "mlp":
                    assert row["matched_difference"] == 0
                records.append({"task": task, "agent": agent, "seed": seed, **row})
                print(task, agent, seed, row["delta"], flush=True)
    with (out / "history.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def summarize(path):
    groups = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            groups[r["task"], r["agent"]].append(r)
    for name, rows in groups.items():
        n = len(rows)
        critical = {12: 2.201, 16: 2.131}[n]
        values = [float(r["delta"]) for r in rows]
        print(
            *name,
            {
                k: round(mean(float(r[k]) for r in rows), 4)
                for k in (*MODES, "erased", "delta", "available", "boundary")
            },
        )
        matched = sum(int(r["matched_last"]) for r in rows)
        print(
            "half_width",
            critical * stdev(values) / n**0.5,
            "matched",
            matched,
            "difference",
            sum(int(r["matched_difference"]) for r in rows) / matched
            if matched
            else None,
        )


def replicate(root, out):
    """Run the preregistered V3 replication with unchanged M8 and M9 methods."""
    seeds = range(301, 317)
    out.mkdir(exist_ok=True, parents=True)
    for task in ("clean", "anchor"):
        run(root, task, "gru", seeds)
    study(root, out, seeds=seeds, agents=("gru",))
    with (out / "runs.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["task", "seed", "updates", "steps", "wall_s", "peak_kib"])
        for task in ("clean", "anchor"):
            for seed in seeds:
                r = json.loads((root / f"{task}-gru-{seed}" / "run.json").read_text())
                writer.writerow(
                    [
                        task,
                        seed,
                        r["updates"],
                        sum(x["steps"] for x in r["curve"]),
                        r["wall_s"],
                        r["peak_kib"],
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--replicate", action="store_true", help="Train the 32 V3 fits from scratch"
    )
    args = p.parse_args()
    if args.replicate:
        if not args.root:
            p.error("--replicate requires a checkpoint root")
        import jax

        with jax.default_device(jax.devices("cpu")[0]):
            replicate(args.root, args.out)
    elif args.root:
        study(args.root, args.out)
    summarize(args.out / "history.csv")
