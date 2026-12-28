"""One reproducible baseline fit, continuation or evaluation on Panel."""

from time import perf_counter

START = perf_counter()
import argparse
import json
import resource
import tomllib
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import numpy as np
from flax import serialization

from mechanism.panel import device
from mechanism.panel.core import Config, generate, initialize, step
from mechanism.panel.exact import cases
from mechanism.panel.learning import ARMS, census
from mechanism.simulator import device as select_device
from mechanism.training.checkpoint import save
from mechanism.training.ppo import Settings, rollout, trainer
from mechanism.training.ppo import initialize as init_policy
from mechanism.types import Op


def sample(c, split, start, size):
    if split.startswith("transfer_"):
        from mechanism.panel.transfer import trials

        return trials(split.removeprefix("transfer_"), train=True)
    if c.canonical and c.resets == 0:
        if split in ARMS and split != "even":
            return census(split)
        return [
            t
            for t in cases(c.mixed, c.horizon)
            if (split == "iid" or sum(t.settings) % 2 == int(split == "odd"))
            and (
                c.anchors is None
                or sum(r.op != Op.XOR for r in t.worlds[0].rules[2:-1]) == c.anchors
            )
        ]
    return [generate(c, i, split) for i in range(start, start + size)]


def load(folder):
    folder = Path(folder)
    meta = json.loads((folder / "settings.json").read_text())
    c = Config(**meta["world"])
    cfg = Settings(**meta["training"])
    template = init_policy(cfg, device.pack([generate(c, 0)]), protocol=device)
    state, key = serialization.from_bytes(
        (template, None), (folder / "model.msgpack").read_bytes()
    )
    state, key = jax.device_put((state, key))
    return c, cfg, state, key, meta["updates"], meta["split"]


def greedy(state, c, cfg, trials, memory):
    @jax.jit
    def measure(state, w):
        t = rollout(
            state,
            w,
            jax.random.key(0),
            c.horizon * c.episodes,
            cfg.width,
            greedy=True,
            memory=memory,
            protocol=device,
        )
        return t.action, t.valid, t.reward.sum(0)

    actions, valid, scores = jax.device_get(measure(state, device.pack(trials)))
    episodes = np.zeros((len(trials), c.episodes), dtype=int)
    traces = []
    for i, trial in enumerate(trials):
        trace = actions[:, i][valid[:, i]].tolist()
        s = initialize(trial)
        for a in trace:
            episode = s.episode
            s, r, _, _ = step(trial, s, a)
            episodes[i, episode] += r
        if not s.done or episodes[i].sum() != scores[i]:
            raise AssertionError("scalar replay disagrees")
        traces.append(trace)
    return episodes, traces


def training_bank(c, source, deadlines):
    """Cross the layout bank with the requested budgets before uniform sampling."""
    if deadlines is None:
        return sample(c, source, 80000, 512), c.horizon
    if not deadlines or min(deadlines) < 3 or len(set(deadlines)) != len(deadlines):
        raise ValueError("use distinct deadlines of at least three actions")
    bank = [
        t for h in deadlines for t in sample(replace(c, horizon=h), source, 80000, 512)
    ]
    return bank, max(deadlines)


def run(args):
    deadlines = args.deadlines
    if args.resume:
        c, cfg, state, key, offset, split = load(args.resume)
        saved = json.loads((args.resume / "settings.json").read_text()).get("deadlines")
        if deadlines is not None and deadlines != saved:
            raise ValueError("resume uses the checkpoint's training deadlines")
        deadlines = saved
    else:
        c = Config(**tomllib.loads(args.config.read_text()))
        cfg = Settings(agent=args.agent, batch=args.batch, seed=args.seed)
        state = init_policy(cfg, device.pack([generate(c, 0)]), protocol=device)
        offset, split, key = 0, args.split, jax.random.PRNGKey(10000 + cfg.seed)
    redraw = split == "redraw" or split.startswith("redraw_transfer_")
    source = "iid" if split == "redraw" else split.removeprefix("redraw_")
    if args.samples < 1 or cfg.batch < 1:
        raise ValueError("use positive batch and evaluation sizes")
    if args.updates < 0 or (args.updates == 0 and not args.resume):
        raise ValueError("use positive updates or evaluate a checkpoint")
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("use an empty output directory")
    steps = resets = 0
    curve = []
    if args.updates:
        bank, longest = training_bank(c, source, deadlines)
        pool = device.pack(bank)
        # M4 uses a shared nine-step scan with padding even on eight-step paths.
        horizon = longest * c.episodes
        if c.canonical and c.resets == 0 and longest <= 9:
            horizon = 9
        fit = trainer(
            cfg,
            horizon,
            protocol=device,
            resample=partial(device.redraw, c) if redraw else None,
        )
        for i in range(0, args.updates, 500):
            count = min(args.updates - i, 500)
            state, key, (scores, valid, used) = jax.block_until_ready(
                fit(state, key, pool, count)
            )
            steps += int(valid.sum())
            resets += int(used.sum())
            curve.append(
                {
                    "updates": offset + i + count,
                    "score": float(scores.mean()),
                    "steps": int(valid.sum()),
                }
            )
        if not all(np.isfinite(p).all() for p in jax.tree.leaves(state.params)):
            raise ArithmeticError("nonfinite model")
        save(
            args.out,
            c,
            cfg,
            state,
            key,
            offset + args.updates,
            split,
            deadlines=deadlines,
        )
    trained = perf_counter()
    if source.startswith("transfer_") and args.eval_split == "iid":
        from mechanism.panel.transfer import trials as transfer_trials

        trials = transfer_trials(source.removeprefix("transfer_"))
    else:
        trials = sample(c, args.eval_split, 81000, args.samples)
    rewards, traces = greedy(state, c, cfg, trials, args.memory)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "traces.json").write_text(
        json.dumps({"actions": traces, "wins": rewards.tolist()}) + "\n"
    )
    report = {
        "train_split": split,
        "training_deadlines": deadlines,
        "evaluation_horizon": c.horizon,
        "eval_split": args.eval_split,
        "memory": args.memory,
        "device": str(jax.tree.leaves(state.params)[0].device),
        "updates": offset + args.updates,
        "train_steps": steps,
        "physical_resets": resets,
        "score": float(rewards.sum(1).mean()),
        "per_episode": rewards.mean(0).tolist(),
        "trials": len(trials),
        "eval_steps": sum(map(len, traces)),
        "training_and_setup_s": trained - START,
        "total_s": perf_counter() - START,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "curve": curve,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/panel/tiny.toml"))
    p.add_argument("--agent", choices=["gru", "mlp"], default="gru")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--updates", type=int, default=500)
    p.add_argument("--split", choices=["iid", "even", "redraw"], default="iid")
    p.add_argument("--eval-split", choices=["iid", "even", "odd"], default="iid")
    p.add_argument(
        "--memory", choices=["carry", "erase", "episode", "reset"], default="carry"
    )
    p.add_argument(
        "--deadlines",
        type=int,
        nargs="+",
        help="Uniform training budgets per order. Evaluate at the config horizon.",
    )
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    with jax.default_device(select_device(args.device)):
        run(args)
