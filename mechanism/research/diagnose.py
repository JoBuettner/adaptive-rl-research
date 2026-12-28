"""M1: where does sparse PPO stop learning? Complete clean chain censuses."""

import argparse
import csv
import json
import resource
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from mechanism.generator import Config, generate
from mechanism.reference.simulator import initialize as reset_world
from mechanism.reference.simulator import step
from mechanism.simulator import pack
from mechanism.training.checkpoint import save
from mechanism.training.ppo import Settings, initialize, rollout, trainer

SEEDS = range(31, 39)
ARMS = ((1, "chain"), (2, "chain"), (2, "parallel"), (4, "chain"))


def cases(n, topology="chain"):
    c = Config(n, 5 * n, topology=topology, permute=False)
    worlds = {
        "".join(map(str, codes)): generate(c, 0, codes=codes).world
        for codes in product(range(4), repeat=n)
    }
    return c, worlds


def audit(w, actions):
    """Classify the first irreversible failed latch, then finish the real trajectory."""
    s = reset_world(w)
    first = "none"
    failure_at = 0
    probes = 0
    repeats = 0
    for t, act in enumerate(actions, 1):
        i = act // 3
        nxt = step(w, s, act)[0]
        if first == "none" and any(nxt.damaged):
            req = w.rules[i].parents[2:]
            first = "order" if req and not s.bits[req[0]] else "setting"
            failure_at = t
        probes += act % 15 in (8, 11)
        repeats += act % 3 != 2 and s.bits[i] == act % 3
        s = nxt
    if not s.terminal and s.steps != 0:
        raise AssertionError("trajectory incomplete")
    return {
        "win": int(s.terminal),
        "complete": sum(s.bits[4::5]),
        "failure": first,
        "at": failure_at,
        "probes": probes,
        "redundant_sets": repeats,
        "steps": len(actions),
    }


def run_arm(root, n, topology, agent, seeds=SEEDS, chunk=250, blocks=6):
    c, worlds = cases(n, topology)
    w = pack(list(worlds.values()))
    cfg = Settings(agent=agent)
    template = initialize(cfg, w)
    fit = trainer(cfg, c.horizon)

    @jax.jit
    def measure(state, w):
        t = rollout(
            state,
            w,
            jax.random.key(0),
            c.horizon,
            cfg.width,
            greedy=True,
            entity=agent == "entity",
        )
        return t.reward.sum(0), t.action, t.valid

    for seed in seeds:
        folder = root / f"{agent}-{topology}-{n}-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "run.json"
        if path.exists():
            if json.loads(path.read_text())["updates"] != chunk * blocks:
                raise ValueError(f"mismatched run in {folder}")
            continue
        tic = perf_counter()
        params = initialize(replace(cfg, seed=seed), w).params
        state = template.replace(params=params)
        key = jax.random.PRNGKey(10000 + seed)
        curve = []
        for block in range(blocks):
            start = perf_counter()
            state, key, (scores, steps, resets) = jax.block_until_ready(
                fit(state, key, w, chunk)
            )
            elapsed = perf_counter() - start
            wins, acts, valid = jax.device_get(measure(state, w))
            if int(resets.sum()) or not np.isfinite(np.asarray(scores)).all():
                raise ArithmeticError(folder)
            curve.append(
                {
                    "updates": chunk * (block + 1),
                    "steps": int(steps.sum()),
                    "wins": int(scores.sum() * cfg.batch),
                    "positive_batches": int((scores > 0).sum()),
                    "greedy_correct": int(wins.sum()),
                    "fit_s": round(elapsed, 4),
                }
            )
        if not all(np.isfinite(p).all() for p in jax.tree.leaves(state.params)):
            raise ArithmeticError("nonfinite model")
        rows = {}
        for j, (code, world) in enumerate(worlds.items()):
            actions = acts[:, j][valid[:, j]].tolist()
            rows[code] = audit(world, actions)
            assert rows[code]["win"] == wins[j]
            rows[code]["actions"] = " ".join(map(str, actions))
        save(folder, c, replace(cfg, seed=seed), state, key, blocks * chunk, "census")
        result = {
            "agent": agent,
            "n": n,
            "topology": topology,
            "seed": seed,
            "updates": blocks * chunk,
            "curve": curve,
            "rows": rows,
            "wall_s": round(perf_counter() - tic, 4),
            "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        tmp = folder / "partial.json"
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        print(
            folder,
            curve[-1]["greedy_correct"],
            len(worlds),
            result["wall_s"],
            flush=True,
        )


def collect(root, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "fit.csv").open("w") as f, (out / "trace.csv").open("w") as g:
        w = csv.writer(f, lineterminator="\n")
        v = csv.writer(g, lineterminator="\n")
        w.writerow(
            [
                "agent",
                "n",
                "topology",
                "seed",
                "updates",
                "steps",
                "wins",
                "positive_batches",
                "greedy_correct",
                "fit_s",
                "wall_s",
                "peak_kib",
            ]
        )
        v.writerow(
            [
                "agent",
                "n",
                "topology",
                "seed",
                "code",
                "win",
                "complete",
                "failure",
                "at",
                "probes",
                "redundant_sets",
                "steps",
                "actions",
            ]
        )
        for n, topology in ARMS:
            for a in ("gru", "entity"):
                for seed in SEEDS:
                    r = json.loads(
                        (root / f"{a}-{topology}-{n}-{seed}" / "run.json").read_text()
                    )
                    assert r["updates"] == 1500 and len(r["rows"]) == 4**n
                    for row in r["curve"]:
                        w.writerow(
                            [
                                a,
                                n,
                                topology,
                                seed,
                                *row.values(),
                                r["wall_s"],
                                r["peak_kib"],
                            ]
                        )
                    for code, row in r["rows"].items():
                        v.writerow([a, n, topology, seed, code, *row.values()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        run_arm(args.root, 2, "chain", "gru", seeds=[0], chunk=2, blocks=1)
    else:
        for n, topology in ARMS:
            for agent in ("gru", "entity"):
                run_arm(args.root, n, topology, agent)
        if args.out:
            collect(args.root, args.out)
