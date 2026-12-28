"""Four matched potion uses. Permit or block transfer after decision four."""

import csv
import json
import time
from itertools import product

import jax
import jax.numpy as j
import numpy as np

from .episodic import ROOT, B, describe, draw, load, record, rollout, scores
from .field import contrast


def lists(counts, key):
    """Shuffle the actual vials. Cover one per pair first or use shuffle as is."""
    rand = np.random.default_rng(key)
    out = []
    for row in counts:
        order = rand.permutation(np.repeat(np.arange(6), row))
        seen = set()
        cover = []
        rest = []
        for color in order:
            (rest if color // 2 in seen else cover).append(color)
            seen.add(color // 2)
        out.append([order[:4], (cover + rest)[:4]])
    return (
        np.array(out, np.int32).transpose(1, 2, 0)
        + np.array([0, 7, 14, 0], np.int32)[None, :, None]
    )


def opening(params, db, d, key):
    def play(d):
        return rollout(params, db, d, key, "assay")[3][:4]

    other = draw(jax.random.fold_in(key, 200), db, B)
    return play(d), play(dict(d, m=other["m"], g=other["g"]))


def replay(params, db, d, key, moves):
    _, valid, _, a, _, rewards, delta = rollout(params, db, d, key, "assay", moves)
    ok = j.take_along_axis(valid, a[..., None], axis=-1).all()
    pairs = (jax.nn.one_hot(a[:4] % 7 // 2, 3) * (delta[:4] != 0)[..., None]).max(0).sum(-1)
    return rewards[:15].sum(0), rewards[15:].sum(0), pairs, ok


def frozen_choice():
    """Exact probabilities of the first action, with a clamped, legal history."""
    worlds = np.array(list(product(range(2), repeat=5)), int)
    r, u, rev, order, last = worlds.T
    idx = np.arange(len(r))
    db = load("tables")
    view = db["view"][7, 0]
    assert np.array_equal(view[7, :3], [1, 1, 1])
    n = len(r)
    empty = (j.zeros((n, 27, 6), j.int32), j.zeros((n, 6), j.int32))

    def code(st):
        return ((view[st, :3] + 1) @ j.array([1.0, 3.0, 9.0])).astype(j.int32)

    def write(mem, st, col, outcome):
        return record(mem, code(st), j.full(n, col), j.array(outcome))

    cue = write(empty, 2 - rev, 5, (r == 1 - rev).astype(int))
    answered = write(cue, 5 + r, 0, -(u == r).astype(int))
    demo = write(cue, 6 - u, 1, np.ones(n, int))

    def read(weights, mem, slot_order, col, trial):
        st = j.array(np.stack([6 - slot_order, 5 + slot_order, np.full(n, 8)], axis=1))
        ct = j.zeros((n, 6), j.int32).at[:, col].set(1)
        ids, _, _ = describe(view[st], ct, mem, trial * 15)
        valid = ids[:, j.array([col, 7 + col, 6, 13, 21])]
        return np.asarray(jax.nn.softmax(weights[valid], axis=1))

    out = {}
    for seed in range(61, 64):
        weights = scores(dict(np.load(ROOT / f"p{seed}.npz")))
        p = read(weights, cue, order, 0, 1)
        target = order ^ (1 - r)
        assert np.allclose(p[:, 0], p[:, 1])
        row = {
            "test": float(p[:, :2].sum(1).mean()),
            "correct_given_test": float((p[idx, target] / p[:, :2].sum(1)).mean()),
        }
        for name, mem in [("none", cue), ("informed", answered), ("demo", demo)]:
            prob = read(weights, mem, last, 1, 2)
            row[name + "_correct_first"] = float(prob[idx, last ^ u].mean())
            row[name + "_conditional"] = float((prob[idx, last ^ u] / prob[:, :2].sum(1)).mean())
        out[seed] = row
    print(out)
    (ROOT / "frozen.json").write_text(json.dumps(out, indent=2) + "\n")


def main():
    start = time.perf_counter()
    frozen_choice()
    worlds = dict(np.load(ROOT / "field.npz"))
    db = load("tables")
    choose, run = jax.jit(opening), jax.jit(replay)
    rows = []
    for seed in (61, 62, 63):
        p = dict(np.load(ROOT / f"p{seed}.npz"))
        for lo in range(0, len(worlds["m"]), B):
            d = {k: v[lo : lo + B] for k, v in worlds.items()}
            key = jax.random.fold_in(jax.random.key(seed + 32000), lo)
            own, donor = choose(p, db, d, key)
            random, cover = lists(d["c"][:, 0], seed * 100000 + lo)
            assert np.array_equal(own[0], donor[0])
            batch = [{"seed": int(k), "fit": seed} for k in d["seeds"]]
            for name, moves in zip(
                ("own", "donor", "random", "cover"), (own, donor, random, cover), strict=True
            ):
                first, later, known, ok = jax.device_get(run(p, db, d, key, moves))
                cut = j.concatenate([moves, j.full((1, B), 21, j.int32)])
                zero, read, _, ok2 = jax.device_get(run(p, db, d, key, cut))
                assert ok and ok2 and not np.any(zero)
                tape = np.asarray(moves)
                for i, row in enumerate(batch):
                    for metric, v in zip(
                        ("first", "later", "known", "cut"), (first, later, known, read), strict=True
                    ):
                        row[name + "_" + metric] = int(v[i])
                    row[name + "_tape"] = "".join(map(str, tape[:, i] % 7))
            rows.extend(batch)
    with (ROOT / "assay.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    cols = {
        k: np.array([r[k] for r in rows]).reshape(3, -1).mean(0)
        for k in rows[0]
        if "_" in k and not k.endswith("tape")
    }
    summary = {k: float(v.mean()) for k, v in cols.items()}
    for key in ("first", "later", "cut", "known"):
        for name in ("donor", "cover", "random"):
            summary["vs_" + name + "_" + key] = contrast(
                cols["own_" + key] - cols[name + "_" + key]
            )
    summary["seconds"] = time.perf_counter() - start
    print(summary)
    (ROOT / "assay.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
