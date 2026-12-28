"""Public-prior demonstrations and packed six-label trials for matched controls."""

import argparse
import subprocess
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from mechanism.panel.bounds import observations, path
from mechanism.panel.core import Config, build
from mechanism.panel.pressure import DATA
from mechanism.panel.prior import Prior, assignments, deploy, next_test
from mechanism.panel.results import read

BUDGETS = (5, 15, 24)
Q = 20  # 4 * sensor + dial position. Q + position means deliver there.
SIZE = 2560
LIMIT = Q + 1
OPS = tuple(assignments(5, True, 2))


def partition():
    """Hold out entire latent assignments across all 32 orientations."""
    ids = np.random.default_rng(6012026).permutation(SIZE)
    return np.sort(ids[512:]), np.sort(ids[:512])


def edges(i):
    return path(map(int, format(i, "05b")))


def trial(i, j, h):
    c = Config(6, h, mixed=True, anchors=2, topology="path")
    return build(c, edges(i), ((0, 5),), [(j >> k) & 1 for k in range(6)], OPS[j // 64])


@lru_cache(maxsize=32)
def public(i):
    prior = Prior(edges(i), anchors=2)
    return prior, prior.targets((0, 5))


def tables():
    words = np.stack([observations(*public(i)) for i in range(32)])
    assert words.shape == (32, SIZE)
    assert all(len(np.unique(row >> 2)) == SIZE for row in words)
    return words


def fixed_trace(i, h, script, word):
    prior, targets = public(i)
    b, xy = prior.all, 0
    while True:
        q, script = next_test(b, targets, xy, h, prior, script, "fixed")
        if q is None:
            yield Q - deploy(b, targets, xy, h)[1]
            return
        yield q
        h -= 1 + (xy ^ (q % 4)).bit_count()
        xy = q % 4
        yes = b & prior.queries[q]
        b = yes if word & (1 << (2 + q)) else b ^ yes


def adaptive(executable, words):
    # Input groups depend only on public results of five paid measurements.
    code = sum(((words >> (4 * i + 2)) & 1) << i for i in range(5))
    groups = [np.flatnonzero(code == k) for k in range(32)]
    payload = "".join(
        f"{len(g)} " + " ".join(map(str, words[g])) + "\n" for g in groups
    )
    lines = subprocess.run(
        [str(executable.resolve())],
        input=payload,
        capture_output=True,
        check=True,
        text=True,
    ).stdout.splitlines()
    for j, line in zip(np.concatenate(groups), lines, strict=True):
        yield j, [0, 4, 8, 12, 16, *map(int, line.split())]


def audit(words, traces, h, *, fixed):
    """Enforce public decisions, no repeated test and physical budget on all rows."""
    choices, prefix = {}, {}
    hits = steps = 0
    for word, seq in zip(words.tolist(), traces.tolist(), strict=True):
        seen = lit = xy = 0
        left = h
        for depth, a in enumerate(seq):
            assert 0 <= a < Q + 4
            key = (seen, lit, xy, left)
            if choices.setdefault(key, a) != a:
                raise ValueError("inconsistent decision on identical public histories")
            left -= 1 + (xy ^ (a % 4)).bit_count()
            xy = a % 4
            if a >= Q:
                assert left >= 0 and all(x == -1 for x in seq[depth + 1 :])
                hits += int((word & 3) == xy)
                steps += h - left
                break
            assert not seen & (1 << a)
            if fixed and prefix.setdefault(depth, a) != a:
                raise ValueError("fixed experiments branched")
            seen |= 1 << a
            lit |= seen & (word >> 2)
        else:
            raise ValueError("missing delivery")
    return hits, steps


def teach(executable, dest):
    start = perf_counter()
    fixed = {
        (int(r["orientation"], 2), int(r["budget"])): r
        for r in read(DATA / "frontier/bounds.csv")
    }
    ref = {
        int(r["orientation"], 2): int(r["wins"])
        for r in read(DATA / "frontier/replay.csv")
        if r["method"] == "adaptive"
    }
    words = tables()
    actions = np.full((2, len(BUDGETS), 32, SIZE, LIMIT), -1, dtype=np.int8)
    steps = np.zeros((2, 3), int)
    for i, systems in enumerate(words):
        for k, h in enumerate(BUDGETS):
            row = fixed[i, h]
            script = tuple(map(int, row["script"].split()))
            for j, w in enumerate(systems):
                seq = list(fixed_trace(i, h, script, int(w)))
                actions[0, k, i, j, : len(seq)] = seq
            if h == 15:
                for j, seq in adaptive(executable, systems):
                    actions[1, k, i, j, : len(seq)] = seq
            else:
                actions[1, k, i] = actions[0, k, i]
            for arm in (0, 1):
                wins, total = audit(systems, actions[arm, k, i], h, fixed=not arm)
                assert wins == (ref[i] if h == 15 and arm else int(row["exact_fixed"]))
                steps[arm, k] += total
        print(i, round(perf_counter() - start, 2), flush=True)
    with dest.open("xb") as f:
        np.savez_compressed(f, actions=actions, steps=steps)
    print(steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    teach(args.solver, args.out)
