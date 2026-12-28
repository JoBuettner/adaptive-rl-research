"""Learn only which assay to choose. All controllers share optimal final allocation."""

import csv
import gc
import json
import time
from collections import defaultdict

import numpy as np

from .core import ROOT, canonical, catalog, schedule
from .solve import Solver
from .study import interval

SEEDS = (81, 82, 83)


def plans():
    val = [(s, schedule(s, 5)) for s in range(932000, 932064)]
    seen = {canonical(p) for _, p in val}
    train = []
    seed = 951000
    while len(train) < 256:
        p = schedule(seed, 5)
        code = canonical(p)
        if code not in seen:
            train.append((seed, p))
            seen.add(code)
        seed += 1
    return train, val


def encode(plan, t, hist):
    # Assign canonical color numbers by final order and orientation.
    colors = {}
    for i, r in enumerate(plan[-3:]):
        colors[r.color] = 2 * i
        colors[r.color ^ 1] = 2 * i + 1

    def key(a, other):
        p = {a: 0, other[0]: 1, other[1]: 2}

        def outcome(v):
            return 0 if not v else 1 + 2 * p[(v - 1) // 2] + (v - 1) % 2

        past = tuple(sorted({(colors[x // 3], p[x % 3], outcome(v)) for x, v in hist}))

        def row(r):
            return (colors[r.color], sum(1 << p[i] for i in r.targets))

        return (past, row(plan[t])), tuple(row(r) for r in plan[t + 1 : -3])

    states = []
    for a in plan[t].targets:
        other = [i for i in range(3) if i != a]
        states.append(min(key(a, other), key(a, other[::-1])))
    return states


def features(states):
    # Past public outcomes as a sparse transition table, then remaining menus.
    x = np.zeros((3, 18 * 7 + 5 * 9), np.float32)
    for i, ((past, now), future) in enumerate(states):
        for c, axis, v in past:
            x[i, (3 * c + axis) * 7 + v] = 1
        for j, (c, bits) in enumerate((now,) + future):
            start = 126 + j * 9
            x[i, start + c] = 1
            for z in range(3):
                x[i, start + 6 + z] = (bits >> z) & 1
    return x


def teach(g, counts, records):
    def visit(t, b, hist):
        if t == g.k:
            return
        a = g.opt(t, b)[1]
        states = encode(g.plan, t, hist)
        weight = b.bit_count()
        label = g.menu[t].index(a)
        for i, (key, _) in enumerate(states):
            counts[key][int(i == label)] += weight
        records.append((features(states), len(states), weight, label))
        for s, _, v in g.children(t, b, a):
            visit(t + 1, s, hist + ((a, v),))

    visit(0, g.s.full, ())


def train(records, short=False):
    import jax
    import jax.numpy as j
    import optax

    feats, size, weight, labels = map(np.array, zip(*records))
    if short:
        feats[:, :, 135:] = 0
    opt = optax.adam(0.003)

    @jax.jit
    def fit(p, state, x, n, label):
        def loss(w):
            h = j.tanh(x @ w[0] + w[1])
            h = j.tanh(h @ w[2] + w[3])
            logits = j.where(j.arange(3)[None, :] < n[:, None], h @ w[4], -1e8)
            return optax.softmax_cross_entropy_with_integer_labels(logits, label).mean()

        updates, state = opt.update(jax.grad(loss)(p), state, p)
        return optax.apply_updates(p, updates), state

    models = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)

        def w(*shape, rng=rng):
            return j.asarray(rng.normal(size=shape) * 0.12, j.float32)

        p = [w(171, 64), j.zeros(64), w(64, 64), j.zeros(64), w(64)]
        state = opt.init(p)
        batches = rng.choice(len(records), (1000, 256), p=weight / weight.sum())
        for ix in batches:
            p, state = fit(p, state, feats[ix], size[ix], labels[ix])
        models.append(list(map(np.asarray, p)))
        np.savez(ROOT / (("short" if short else "imitate") + f"{seed}.npz"), *models[-1])
    return models


def evaluate(g, counts, p=None, mode="full"):
    hits = 0

    def visit(t, b, hist):
        nonlocal hits
        if t == g.k:
            v = g.opt(t, b)[0]
            return v, v
        states = encode(g.plan, t, () if mode == "blank" else hist)
        if all(key in counts for key, _ in states):
            hits += b.bit_count()
        if p is None:

            def freq(key):
                no, yes = counts.get(key, (0, 0))
                return yes / max(1, no + yes)

            scores = [freq(key) for key, _ in states]
        else:
            x = features(states)[: len(states)]
            if mode == "short":
                x[:, 135:] = 0
            scores = np.tanh(np.tanh(x @ p[0] + p[1]) @ p[2] + p[3]) @ p[4]
        a = g.menu[t][int(np.argmax(scores))]
        total = late = 0
        for s, inc, v in g.children(t, b, a):
            res, d = visit(t + 1, s, hist + ((a, v),))
            total += res + inc
            late += d
        return total, late

    v, d = visit(0, g.s.full, ())
    return 9 + v / g.s.n, 9 + d / g.s.n, hits / (g.k * g.s.n)


def main():
    start = time.perf_counter()
    trainset, val = plans()
    counts = defaultdict(lambda: [0, 0])
    records = []
    s = Solver(catalog("chain"))
    for i, (_, plan) in enumerate(trainset):
        teach(s.game(plan), counts, records)
        if i % 10 == 0:
            gc.collect()
    print("teacher", len(records), len(counts), time.perf_counter() - start, flush=True)
    models = train(records)
    restricted = train(records, True)
    for prior in ("chain", "other"):
        evaluate_set(
            Solver(catalog(prior)), val, counts, models, restricted, records, trainset, start, prior
        )


def evaluate_set(s, val, counts, models, restricted, records, trainset, start, prior):
    tag = "transfer" if prior == "chain" else "shift"
    rows = []
    for seed, plan in val:
        g = s.game(plan)
        row = {"seed": seed, "orbit": canonical(plan).hex()}
        for name, model in zip(["lookup", *map(str, SEEDS)], [None, *models], strict=True):
            row[name], row[name + "_late"], row[name + "_coverage"] = evaluate(g, counts, model)
        if prior == "chain":
            for mode, policies in (("short", restricted), ("blank", models)):
                for name, p in zip(SEEDS, policies, strict=True):
                    row[mode + str(name)], row[mode + str(name) + "_late"], _ = evaluate(
                        g, counts, p, mode
                    )
        fixed, late, _ = g.fixed(0, s.full)
        row.update(
            teacher=9 + g.opt(0, s.full)[0] / s.n, fixed=9 + fixed / s.n, fixed_late=9 + late / s.n
        )
        rows.append(row)
        gc.collect()
    with (ROOT / (tag + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    cols = {
        key: np.array([r[key] for r in rows]) for key in rows[0] if key not in ("seed", "orbit")
    }
    out = {k: float(v.mean()) for k, v in cols.items()}
    for suffix in ("", "_late"):
        fixed = cols["fixed" + suffix]
        out["lookup_gain" + suffix] = interval(cols["lookup" + suffix] - fixed)
        out["network_gain" + suffix] = interval(
            np.mean([cols[str(i) + suffix] for i in SEEDS], axis=0) - fixed
        )
        if prior == "chain":
            for mode in ("short", "blank"):
                out[mode + "_gain" + suffix] = interval(
                    np.mean([cols[mode + str(i) + suffix] for i in SEEDS], axis=0) - fixed
                )
    out.update(
        keys=len(counts),
        branches=len(records),
        seconds=time.perf_counter() - start,
        training_seeds=[i for i, _ in trainset],
    )
    print({k: v for k, v in out.items() if k != "training_seeds"})
    (ROOT / (tag + ".json")).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
