"""Existing sparse-return PPO on a complete, balanced tiny panel census."""

import argparse
import csv
import json
import resource
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from mechanism.panel import device
from mechanism.panel.core import Config, initialize, step
from mechanism.panel.exact import cases
from mechanism.simulator import device as select_device
from mechanism.training.checkpoint import save
from mechanism.training.ppo import Settings, rollout, trainer
from mechanism.training.ppo import initialize as init_policy
from mechanism.types import trigger

ARMS = {"clean": (False, 8), "mixed": (True, 9), "varied": (True, 9), "even": (True, 9)}
SEEDS = range(101, 117)


def census(arm):
    mixed, h = ARMS[arm]
    budgets = (3, 5, 7, 9) if arm == "varied" else (h,)
    return [
        t
        for budget in budgets
        for t in cases(mixed, budget)
        if arm != "even" or sum(t.settings) % 2 == 0
    ]


def force_ab(state, w, width):
    """Measure the first sensor at 00 and ask the unmodified actor what comes next."""
    s = device.init_batch(w)
    x, mask, _ = device.inputs(device.observe_batch(w, s), "carry")
    params = {"params": state.params}
    h, _, _ = state.apply_fn(params, jnp.zeros((x.shape[0], width)), x, mask)
    s = device.step_batch(w, s, jnp.full((x.shape[0],), trigger(2), jnp.int32))[0]
    x, mask, _ = device.inputs(device.observe_batch(w, s), "carry")
    _, logits, _ = state.apply_fn(params, h, x, mask)
    return s.last_reading, jnp.argmax(logits, -1)


def assessor(width):
    @jax.jit
    def measure(state, w):
        def greedy(memory):
            r = rollout(
                state,
                w,
                jax.random.key(0),
                9,
                width,
                greedy=True,
                memory=memory,
                protocol=device,
            )
            return r.action, r.valid, r.reward.sum(0)

        return greedy("carry"), greedy("erase"), force_ab(state, w, width)

    return measure


def replay(trials, record):
    actions, valid, rewards = record
    wins = probes = used = 0
    for i, t in enumerate(trials):
        s = initialize(t)
        for a in actions[:, i][valid[:, i]]:
            s = step(t, s, int(a))[0]
            probes += int(a in (8, 11))
            used += 1
        assert s.done and s.last_reward == rewards[i]
        wins |= int(s.last_reward) << i
    return hex(wins), probes, used


def evaluate(state, assess, mixed):
    rows = []
    for budget in (3, 5, 7, 9) if mixed else (8,):
        trials = list(cases(mixed, budget))
        carry, erase, (readings, choices) = jax.device_get(
            assess(state, device.pack(trials))
        )
        wins, probes, steps = replay(trials, carry)
        erased, _, _ = replay(trials, erase)
        first = np.unique(carry[0][0])
        assert len(first) == 1
        forced = [np.unique(choices[readings == b]) for b in (0, 1)]
        assert all(len(a) == 1 for a in forced)
        rows.append(
            {
                "budget": budget,
                "cases": len(trials),
                "wins": wins,
                "erased": erased,
                "probes": probes,
                "actions": steps,
                "first": int(first[0]),
                "after_dark": int(forced[0][0]),
                "after_light": int(forced[1][0]),
            }
        )
    return rows


def train(root, agent, arms, seeds, chunk, blocks):
    cfg = Settings(agent=agent)
    template = init_policy(cfg, device.pack(census("clean")), protocol=device)
    fit = trainer(cfg, 9, protocol=device)
    assess = assessor(cfg.width)
    for arm in arms:
        mixed, h = ARMS[arm]
        c = Config(mixed=mixed, horizon=h, canonical=True)
        pool = device.pack(census(arm))
        for seed in seeds:
            folder = root / f"{agent}-{arm}-{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            out = folder / "run.json"
            if out.exists():
                old = json.loads(out.read_text())
                if (old["chunk"], len(old["curve"])) != (chunk, blocks):
                    raise ValueError(f"mismatched run in {folder}")
                continue
            start = perf_counter()
            setting = replace(cfg, seed=seed)
            params = init_policy(setting, pool, protocol=device).params
            state = template.replace(params=params)
            key = jax.random.PRNGKey(10000 + seed)
            curve = []
            for j in range(blocks):
                tic = perf_counter()
                state, key, (scores, steps, resets) = jax.block_until_ready(
                    fit(state, key, pool, chunk)
                )
                cost = perf_counter() - tic
                if int(resets.sum()) or not np.isfinite(np.asarray(scores)).all():
                    raise ArithmeticError(folder)
                curve.append(
                    {
                        "updates": (j + 1) * chunk,
                        "steps": int(steps.sum()),
                        "wins": int(scores.sum() * cfg.batch),
                        "seconds": round(cost, 4),
                    }
                )
            if not all(np.isfinite(p).all() for p in jax.tree.leaves(state.params)):
                raise ArithmeticError("nonfinite model")
            rows = evaluate(state, assess, mixed)
            save(folder, c, setting, state, key, blocks * chunk, arm)
            record = {
                "chunk": chunk,
                "curve": curve,
                "rows": rows,
                "wall_s": round(perf_counter() - start, 4),
                "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            tmp = folder / "partial.json"
            tmp.write_text(json.dumps(record))
            tmp.replace(out)
            print(folder, rows[-1]["wins"], record["wall_s"], flush=True)


def collect(root, out):
    out.mkdir(exist_ok=True, parents=True)
    for group in ("curve", "rows"):
        writer = None
        with (out / f"{group}.csv").open("w") as f:
            for agent in ("gru", "mlp"):
                for arm in ARMS:
                    for seed in SEEDS:
                        v = json.loads(
                            (root / f"{agent}-{arm}-{seed}" / "run.json").read_text()
                        )
                        assert v["chunk"] == 500 and len(v["curve"]) == 8
                        for r in v[group]:
                            row = {"agent": agent, "arm": arm, "seed": seed, **r}
                            if group == "curve":
                                row.update(wall_s=v["wall_s"], peak_kib=v["peak_kib"])
                            if writer is None:
                                writer = csv.DictWriter(
                                    f, fieldnames=row, lineterminator="\n"
                                )
                                writer.writeheader()
                            writer.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    with jax.default_device(select_device(args.device)):
        for agent in ("gru", "mlp"):
            if args.smoke:
                train(args.root, agent, ("varied",), (0,), 2, 1)
            else:
                train(args.root, agent, ARMS, SEEDS, 500, 8)
        if args.out and not args.smoke:
            collect(args.root, args.out)
