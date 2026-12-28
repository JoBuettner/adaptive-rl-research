"""Greedy census and planner-only interventions for matched Panel policies."""

import argparse
import json
import resource
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from mechanism.panel import matched
from mechanism.panel.fit_matched import ARMS, SEEDS, load
from mechanism.panel.lessons import BUDGETS, LIMIT, SIZE, Q, partition, tables, trial
from mechanism.panel.play import play
from mechanism.panel.readout import replay
from mechanism.types import set_input, trigger


@partial(jax.jit, static_argnames=("adaptive", "supply", "map_answer"))
def evaluate(
    params,
    words,
    i,
    j,
    h,
    *,
    adaptive,
    supply=False,
    map_answer=False,
    demo=None,
    donor=None,
):
    """Queries, stopping and answer. Only the simulator indexes a particular world."""
    world = words[i, j]
    policy = matched.Policy(adaptive)

    start = matched.initial(i, jnp.full_like(i, h))
    states, actions, final, a = matched.rollout(
        policy, params, start, world, demo=demo, donor=donor
    )
    valid = states.left > 0
    reads = valid.sum(0) - 1
    idx = (reads, jnp.arange(len(i)))
    best = matched.ideal(final, words)
    if supply:
        a = Q + jnp.argmax(policy.apply({"params": params}, final)[1], axis=1)
    if map_answer:
        a = best
    actions = actions.at[idx].set(a)
    expected = h - final.left + matched.cost(final.xy, a % 4)
    return {
        "win": (a - Q) == (world & 3),
        "ideal": (best - Q) == (world & 3),
        "steps": expected,
        "reads": reads,
        "trace": jnp.where(valid, actions, -1).T.astype(jnp.int8),
    }


def physical(seq):
    xy = 0
    for a in map(int, seq):
        for axis, bit in enumerate((2, 1)):
            if (xy ^ a) & bit:
                yield set_input(axis, int(bool(a & bit)))
        xy = a % 4
        if a >= Q:
            yield trigger(7)
            return
        yield trigger(2 + a // 4)
    raise ValueError("missing delivery")


def check(data, i, j, h, fixed):
    """Check all costs and fixed prefixes. Replay one system per orientation."""
    seq = data["trace"]
    col = np.arange(LIMIT)[None, :]
    valid = col <= data["reads"][:, None]
    assert np.array_equal(seq >= 0, valid)
    assert np.array_equal(seq >= Q, col == data["reads"][:, None])
    assert seq.max() < Q + 4
    xy = seq % 4
    change = xy ^ np.pad(xy[:, :-1], ((0, 0), (1, 0)))
    expected = ((1 + np.bitwise_count(change)) * valid).sum(1)
    np.testing.assert_array_equal(data["steps"], expected)
    assert expected.max() <= h
    tests = np.where((seq >= 0) & (seq < Q), seq, -1)
    if fixed:
        by_layout = tests.reshape(32, -1, LIMIT)
        assert np.all(
            (by_layout == -1) | (by_layout == by_layout.max(1, keepdims=True))
        )
    for layout in range(32):
        r = layout * (len(i) // 32) + layout
        t = trial(int(i[r]), int(j[r]), h)
        events = play(t, replay(list(physical(seq[r]))))
        assert len(events) == expected[r] and events[-1].reward == data["win"][r]


def collect(meta, params, table, demos, h, *, shuffle=False):
    arm = meta["arm"]
    k = BUDGETS.index(h)
    ids = partition()[1] if shuffle else np.arange(SIZE)
    i, j = np.indices((32, len(ids)), dtype=np.int32).reshape(2, -1)
    j = ids[j].astype(np.int32)
    donors = None
    if shuffle:
        d = np.random.default_rng(20261228).integers(SIZE, size=len(i))
        donors = table[i, d]
    width = 1024
    batches = []
    for first in range(0, len(i), width):
        s = slice(first, first + width)
        teach = demos[0, k, i[s], j[s]] if arm == "decoder" else None
        result = evaluate(
            params,
            table,
            i[s],
            j[s],
            h,
            adaptive=arm.startswith("adaptive"),
            supply=teach is not None,
            map_answer=arm.endswith("ideal"),
            demo=teach,
            donor=None if donors is None else donors[s],
        )
        batches.append(jax.device_get(result))
    data = {name: np.concatenate([b[name] for b in batches]) for name in batches[0]}
    check(data, i, j, h, not arm.startswith("adaptive"))
    return {key: v.reshape(32, len(ids), *v.shape[1:]) for key, v in data.items()}


def score(folder, out, table, demos):
    start = perf_counter()
    meta, params = load(folder)
    name = folder.name
    if name != f"{meta['arm']}-{meta['seed']}":
        raise ValueError("unexpected checkpoint name")
    path = out / name
    path.mkdir(parents=True, exist_ok=False)
    for h in BUDGETS:
        main = collect(meta, params, table, demos, h)
        _, held = partition()
        data = {**main}
        if meta["arm"].startswith("adaptive"):
            shuffle = collect(meta, params, table, demos, h, shuffle=True)
            data.update({"donor_" + k: v for k, v in shuffle.items()})
        np.savez_compressed(path / f"{h}.npz", **data)
        print(
            name,
            h,
            round(main["win"][:, held].mean(), 4),
            round(main["ideal"][:, held].mean(), 4),
            flush=True,
        )
    stats = {
        "seconds": round(perf_counter() - start, 4),
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (path / "run.json").write_text(
        json.dumps(
            {
                **meta,
                **stats,
                "train_seconds": meta["seconds"],
                "train_kib": meta["peak_kib"],
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    with jax.default_device(jax.devices("cpu")[0]):
        table = tables().astype(np.int32)
        demos = np.load(args.demos)["actions"]
        for arm in args.arms:
            for seed in args.seeds:
                score(args.fits / f"{arm}-{seed}", args.out, table, demos)
