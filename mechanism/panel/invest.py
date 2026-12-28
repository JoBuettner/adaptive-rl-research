"""Exact value of sacrificing immediate success for information across goals.

The exposed four-label path has three candidate orders. A new request is
revealed only at a boundary and is uniform among the unused pairs.
"""

import argparse
import csv
import json
import resource
from functools import lru_cache
from itertools import permutations, product
from math import perm
from pathlib import Path
from time import perf_counter

from mechanism.panel.core import Config, build
from mechanism.panel.play import play
from mechanism.panel.prior import Prior, assignments
from mechanism.types import set_input, trigger

EDGES = ((0, 1), (1, 2), (2, 3))
GOALS = ((0, 2), (0, 3), (1, 3))
MODES = ("plan", "first", "each")


def config(anchor, horizon, episodes):
    return Config(4, horizon, episodes, mixed=anchor, anchors=1 if anchor else None)


class Planner:
    """Value in summed successes over systems and legal future order permutations.

    plan maximizes the trial total, breaking ties by current success.
    first maximizes current success on order one, then the trial total.
    each insists on maximum immediate success on every order, then total.
    """

    def __init__(self, c):
        self.c = c
        self.prior = Prior(EDGES, mixed=c.mixed, anchors=c.anchors)
        self.targets = [self.prior.targets(g) for g in GOALS]
        self.single = lru_cache(2_000_000)(self._single)
        self.future = lru_cache(500_000)(self._future)
        self.value = lru_cache(1_500_000)(self._value)

    def remaining(self, unused):
        return self.c.episodes - (len(GOALS) - unused.bit_count())

    def _future(self, b, unused, myopic):
        """Sum over possible next requests, each equally likely."""
        left = self.remaining(unused)
        if not b or not left:
            return 0
        mode = "each" if myopic and left > 1 else "plan"
        return sum(
            self.value(b, g, unused ^ (1 << g), 0, self.c.horizon, mode)[0]
            for g in range(3)
            if unused & (1 << g)
        )

    def _single(self, b, g, xy, h):
        """Best possible immediate score. Also bounds multi-order choices."""
        if not h:
            return 0, -1
        size = b.bit_count()
        score, action = max(
            ((b & target).bit_count(), p + 12)
            for p, target in enumerate(self.targets[g])
            if (xy ^ p).bit_count() < h
        )
        if score < size and h > 2:
            for q, yes, no, left in self.tests(b, xy, h, 2):
                v = (
                    self.single(yes, g, q % 4, left)[0]
                    + self.single(no, g, q % 4, left)[0]
                )
                if v > score:
                    score, action = v, q
                    if v == size:
                        break
        return score, action

    def tests(self, b, xy, h, reserve):
        # A macro takes the shortest sequence of dial changes, then a trigger.
        # A last-order reading needs two further actions to help the delivery.
        for q, mask in enumerate(self.prior.queries):
            left = h - 1 - (xy ^ (q % 4)).bit_count()
            if left >= reserve:
                yes = b & mask
                if yes and yes != b:
                    yield q, yes, b ^ yes, left

    def _value(self, b, g, unused, xy, h, mode):
        later = self.remaining(unused)
        limit, action = self.single(b, g, xy, h)
        if not later:
            return limit, limit, action
        copies = perm(unused.bit_count(), later)
        limit *= copies
        future_max = later * copies * b.bit_count()
        options = []
        for p, mask in enumerate(self.targets[g]):
            if (xy ^ p).bit_count() < h:
                yes = b & mask
                options.append((yes.bit_count() * copies, 12 + p, yes, b ^ yes, 0))
        for q, yes, no, rest in self.tests(b, xy, h, 0):
            cap = (
                self.single(yes, g, q % 4, rest)[0] + self.single(no, g, q % 4, rest)[0]
            )
            options.append((cap * copies, q, yes, no, rest))
        # Search actions in order of immediate potential. For a myopic
        # decision, no option below the immediate optimum can win. For a trial
        # decision, grant the remaining orders perfect scores to bound it.
        best = (-1, -1, -1)
        for upper, q, yes, no, rest in sorted(options, reverse=True):
            if mode != "plan" and upper < limit:
                break
            if (upper + future_max, upper) <= best[:2]:
                break
            if rest:
                a = self.value(yes, g, unused, q % 4, rest, mode)
                z = self.value(no, g, unused, q % 4, rest, mode)
                total, now = a[0] + z[0], a[1] + z[1]
            else:
                # A delivery reveals correctness. A last-step reading reveals
                # its result across the boundary even when this order times out.
                now = upper
                total = now + self.future(yes, unused, mode == "each")
                total += self.future(no, unused, mode == "each")
            if (total, now) > best[:2]:
                best = (total, now, q)
        assert mode == "plan" or best[1] == limit
        return best

    def policy(self, obs, mode):
        b, unused = self.prior.all, 7
        for episode in range(self.c.episodes):
            g = GOALS.index(obs.order)
            unused ^= 1 << g
            if (episode and mode == "first") or episode == self.c.episodes - 1:
                mode = "plan"
            while obs.episode == episode:
                state = obs.machine.state
                xy = 2 * state.bits[0] + state.bits[1]
                _, _, q = self.value(b, g, unused, xy, state.steps, mode)
                for i, bit in enumerate(divmod(q % 4, 2)):
                    if bit != obs.machine.state.bits[i]:
                        obs = yield set_input(i, bit)
                obs = yield trigger(2 + q // 4)
                mask = self.targets[g][q % 4] if q >= 12 else self.prior.queries[q]
                b &= mask if obs.last_reading else ~mask
                assert b

    def summary(self, mode, g):
        return self.value(self.prior.all, g, 7 ^ (1 << g), 0, self.c.horizon, mode)


def replay(solver, mode, g):
    c = solver.c
    counts = [0] * c.episodes
    wins = [0] * c.episodes
    steps = readings = timeouts = trials = 0
    rest = [goal for i, goal in enumerate(GOALS) if i != g]
    for suffix in permutations(rest, c.episodes - 1):
        for bits in product(range(2), repeat=4):
            for ops in assignments(3, c.mixed, c.anchors):
                t = build(c, EDGES, (GOALS[g], *suffix), bits, ops)
                events = play(t, solver.policy, mode=mode)
                trials += 1
                steps += len(events)
                for e in events:
                    if e.reading >= 0 and e.action != trigger(5):
                        readings += 1
                        timeouts += e.boundary
                    if e.boundary:
                        counts[e.episode] += 1
                        wins[e.episode] |= e.reward << (trials - 1)
    assert counts == [trials] * c.episodes
    scores = [m.bit_count() for m in wins]
    total, now, q = solver.summary(mode, g)
    assert (sum(scores), scores[0]) == (total, now)
    return {
        "anchor": int(c.mixed),
        "episodes": c.episodes,
        "horizon": c.horizon,
        "first_goal": g,
        "mode": mode,
        "draws": trials,
        "total": total,
        "by_order": " ".join(map(str, scores)),
        "initial_test": q,
        "steps": steps,
        "reads": readings,
        "last_reads": timeouts,
        "masks": " ".join(hex(m) for m in wins),
    }


def run(c):
    start = perf_counter()
    solver = Planner(c)
    rows = []
    for g in range(3):
        data = [replay(solver, mode, g) for mode in MODES]
        assert data[0]["total"] >= data[1]["total"] >= data[2]["total"]
        assert data[1]["by_order"].split()[0] == data[2]["by_order"].split()[0]
        rows.extend(data)
    stats = {
        "anchor": int(c.mixed),
        "episodes": c.episodes,
        "horizon": c.horizon,
        "states": solver.value.cache_info().misses,
        "single": solver.single.cache_info().misses,
        "seconds": round(perf_counter() - start, 4),
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    solver.single.cache_clear()
    solver.value.cache_clear()
    solver.future.cache_clear()
    return rows, stats


def study(root, out):
    root.mkdir(exist_ok=True, parents=True)
    records, timing = [], []
    for anchor, e, h in product((False, True), (2, 3), range(3, 10)):
        path = root / f"{int(anchor)}-{e}-{h}.json"
        if not path.exists():
            data = run(config(anchor, h, e))
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(path)
        rows, stats = json.loads(path.read_text())
        print(stats, flush=True)
        records.extend(rows)
        timing.append(stats)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in [("trials", records), ("timing", timing)]:
        with (out / f"{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    study(args.root, args.out)
