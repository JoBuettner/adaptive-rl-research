"""Paired decisions on the expert's public histories with two different goals."""

import csv
import json

import numpy as np

from .core import ROOT, catalog
from .pressure import flipped
from .solve import Solver
from .transfer import SEEDS, encode, features, plans


def winners(g, b):
    t = g.k - 1
    immediate, total = {}, {}
    for a in g.menu[t]:
        parts = g.children(t, b, a)
        immediate[a] = sum(inc for _, inc, _ in parts)
        total[a] = immediate[a] + sum(g.opt(t + 1, sub)[0] for sub, _, _ in parts)
    best = {a for a in total if total[a] == max(total.values())}
    return best, max(immediate[a] for a in best) < max(immediate.values())


def decide(g, b, history, models):
    t = g.k - 1
    x = features(encode(g.plan, t, history))[: len(g.menu[t])]
    answers, cost = winners(g, b)

    def pick(p):
        logits = np.tanh(np.tanh(x @ p[0] + p[1]) @ p[2] + p[3]) @ p[4]
        return g.menu[t][int(np.argmax(logits))]

    return answers, cost, [pick(p) in answers for p in models]


def measure(s, plan, models):
    g, h = s.game(plan), s.game(flipped(plan))
    counts = {"switch": 0, "sacrifice": 0, "switch_random": 0.0, "sacrifice_random": 0.0}
    for seed in SEEDS:
        counts.update({f"switch_{seed}": 0, f"sacrifice_{seed}": 0})

    def visit(t, b, hist):
        if t < g.k - 1:
            a = g.opt(t, b)[1]
            for sub, _, v in g.children(t, b, a):
                visit(t + 1, sub, hist + ((a, v),))
            return
        n = len(g.menu[t])
        w = b.bit_count()
        orig, cost, ok = decide(g, b, hist, models)
        alt, _, other = decide(h, b, hist, models)
        if orig.isdisjoint(alt):
            counts["switch"] += w
            counts["switch_random"] += w * len(orig) * len(alt) / (n * n)
            for i, seed in enumerate(SEEDS):
                counts[f"switch_{seed}"] += w * int(ok[i] and other[i])
        if cost:
            counts["sacrifice"] += w
            counts["sacrifice_random"] += w * len(orig) / n
            for i, seed in enumerate(SEEDS):
                counts[f"sacrifice_{seed}"] += w * int(ok[i])

    visit(0, s.full, ())
    return counts


if __name__ == "__main__":
    s = Solver(catalog())
    models = []
    for seed in SEEDS:
        with np.load(ROOT / f"imitate{seed}.npz") as f:
            models.append([f[f"arr_{i}"] for i in range(5)])
    rows = [dict(seed=seed, **measure(s, plan, models)) for seed, plan in plans()[1]]
    with (ROOT / "last_test.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    out = {}
    for event in ("switch", "sacrifice"):
        count = sum(row[event] for row in rows)
        out[event] = dict(
            world_schedules=count,
            total=len(rows) * s.n,
            schedules=sum(r[event] > 0 for r in rows),
            **{
                str(m): sum(row[f"{event}_{m}"] for row in rows) / count if count else None
                for m in ["random", *SEEDS]
            },
        )
    print(out)
    (ROOT / "last_test.json").write_text(json.dumps(out, indent=2) + "\n")
