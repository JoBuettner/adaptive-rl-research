"""Nested time controls and a paired intervention on the future payoffs."""

import csv
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np

from .core import ALL, ROOT, Round, schedule
from .study import interval, solver


def plan_for(seed, k):
    rng = np.random.default_rng(seed)
    stock = tuple(Round(int(c), ALL) for _ in range(3) for c in rng.permutation(6))
    return stock[:k] + schedule(seed + 100000, 0)


def flipped(plan):
    return plan[:-3] + tuple(replace(r, color=r.color ^ 1) for r in plan[-3:])


def intervention(g, h):
    # Optimize for g, then give optimal interpretation for h after the probes.
    changed = 0
    sacrifice = 0

    def visit(t, b):
        nonlocal changed, sacrifice
        if t == g.k:
            return h.opt(t, b)[0]
        _v, a = g.opt(t, b)
        if t == g.k - 1:

            def winners(game):
                return {
                    u
                    for u in g.menu[t]
                    if sum(inc + game.opt(t + 1, s)[0] for s, inc, _ in game.children(t, b, u))
                    == game.opt(t, b)[0]
                }

            changed += b.bit_count() * int(winners(g).isdisjoint(winners(h)))
            now = {u: sum(inc for _, inc, _ in g.children(t, b, u)) for u in g.menu[t]}
            sacrifice += b.bit_count() * int(max(now.values()) > max(now[u] for u in winners(g)))
        return sum(inc + visit(t + 1, s) for s, inc, _ in g.children(t, b, a))

    loss = h.opt(0, g.s.full)[0] - visit(0, g.s.full)
    assert loss >= 0
    return changed, sacrifice, loss


def run(seed):
    s = solver("chain")
    groups = {}
    for i, arr in enumerate(s.cat.effects[0]):
        groups[arr.tobytes()] = groups.get(arr.tobytes(), 0) | (1 << i)
    row = {"seed": seed}
    for k in (1, 3, 5, 7, 18):
        plan = plan_for(seed, k)
        g = s.game(plan)
        if k == 18:
            tape = tuple(r.options()[i // 6] for i, r in enumerate(plan[:18]))
            assert sorted(tape) == list(range(18))
            fixed = g.tape(s.full, tape)[1]
            optimum = sum(g.opt(k, b)[0] for b in groups.values())
            assert optimum == fixed
            row[f"revise{k}"] = 9 + fixed / s.n
        else:
            fixed = g.fixed(0, s.full)[1]
            optimum = g.opt(0, s.full, True)[0]
            revised = max(g.revise(s.full, tape)[1] for tape in product(*g.menu[:k]))
            assert fixed <= revised <= optimum
            row[f"revise{k}"] = 9 + revised / s.n
            row[f"total{k}"] = 9 + g.opt(0, s.full)[0] / s.n
            row[f"committed{k}"] = 9 + g.fixed(0, s.full)[0] / s.n
        row[f"fixed{k}"] = 9 + fixed / s.n
        row[f"best{k}"] = 9 + optimum / s.n
        if k == 5:
            changed, cost, loss = intervention(g, s.game(flipped(plan)))
            row.update(switched=changed / s.n, sacrifice=cost / s.n, loss=loss / s.n)
        del g
        gc.collect()
    return row


if __name__ == "__main__":
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(run, range(971000, 971032)))
    with (ROOT / "pressure.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    cols = {k: np.array([row[k] for row in rows]) for k in rows[0] if k != "seed"}
    out = {k: float(v.mean()) for k, v in cols.items()}
    for k in (1, 3, 5, 7, 18):
        out[f"revision_gain{k}"] = interval(cols[f"best{k}"] - cols[f"revise{k}"])
        out[f"gain{k}"] = interval(cols[f"best{k}"] - cols[f"fixed{k}"])
    out["loss95"] = interval(cols["loss"])
    out["seconds"] = time.perf_counter() - start
    print(out)
    (ROOT / "pressure.json").write_text(json.dumps(out, indent=2) + "\n")
