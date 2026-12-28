"""Measure how far a dictionary of demonstrated public histories can transfer."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from mechanism.panel.lessons import BUDGETS, Q, partition, public, tables
from mechanism.panel.pressure import write
from mechanism.panel.prior import deploy, mask


def memorize(words, traces):
    decisions = {}
    steps = 0
    for word, seq in zip(words.tolist(), traces.tolist(), strict=True):
        history = ()
        xy = 0
        for a in seq:
            if decisions.setdefault(history, a) != a:
                raise ValueError("ambiguous demonstration")
            steps += 1 + (xy ^ (a % 4)).bit_count()
            xy = a % 4
            if a >= Q:
                break
            history += ((a, (word >> (a + 2)) & 1),)
    return decisions, steps


def consult(i, word, h, decisions):
    """The ordinary fallback delivers here. MAP is a separate readout diagnostic."""
    prior, targets = public(i)
    b, xy, left, history = prior.all, 0, h, ()
    while True:
        a = decisions.get(history)
        if a is None or a >= Q:
            answer = xy if a is None else a - Q
            best = -deploy(b, targets, xy, left)[1]
            steps = h - left + 1 + (xy ^ answer).bit_count()
            assert steps <= h
            return (
                answer == (word & 3),
                best == (word & 3),
                a is not None,
                steps,
                len(history),
            )
        left -= 1 + (xy ^ (a % 4)).bit_count()
        xy = a % 4
        bit = (word >> (2 + a)) & 1
        history += ((a, bit),)
        yes = b & prior.queries[a]
        b = yes if bit else b ^ yes


def compare(demos):
    train, test = partition()
    for i, words in enumerate(tables()):
        for k, h in enumerate(BUDGETS):
            for arm, name in enumerate(("fixed", "adaptive")):
                traces = demos[arm, k, i]
                lookup, train_steps = memorize(words[train], traces[train])
                rows = [consult(i, int(w), h, lookup) for w in words[test]]
                wins, ideal, known, steps, reads = np.array(rows).T
                teacher = traces[test].max(axis=1) - Q == (words[test] & 3)
                assert np.all(wins[known == 1] == teacher[known == 1])
                yield {
                    "layout": i,
                    "budget": h,
                    "planner": name,
                    "entries": len(lookup),
                    "train_steps": train_steps,
                    "steps": steps.sum(),
                    "reads": reads.sum(),
                    "draws": len(test),
                    "known": known.sum(),
                    "wins": wins.sum(),
                    "ideal": ideal.sum(),
                    "teacher": teacher.sum(),
                    "known_mask": hex(mask(known)),
                    "win_mask": hex(mask(wins)),
                    "ideal_mask": hex(mask(ideal)),
                    "teacher_mask": hex(mask(teacher)),
                }


def sensitivity(demos):
    """Nested training subsets on the primary 15-action contrast."""
    train, test = partition()
    all_words = tables()
    for seed in range(501, 505):
        ids = np.random.default_rng(seed).permutation(train)
        for size in (1, 8, 32, 128, 512, 1024, 2048):
            sub = ids[:size]
            for arm, name in enumerate(("fixed", "adaptive")):
                outcomes = []
                train_steps = entries = 0
                for i, words in enumerate(all_words):
                    lookup, steps = memorize(words[sub], demos[arm, 1, i, sub])
                    train_steps += steps
                    entries += len(lookup)
                    outcomes.extend(consult(i, int(w), 15, lookup) for w in words[test])
                wins, ideal, known, steps, reads = np.array(outcomes).T
                yield {
                    "seed": seed,
                    "count": size,
                    "planner": name,
                    "entries": entries,
                    "train_steps": train_steps,
                    "steps": steps.sum(),
                    "reads": reads.sum(),
                    "draws": len(test) * 32,
                    "known": known.sum(),
                    "wins": wins.sum(),
                    "ideal": ideal.sum(),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sensitivity", type=Path)
    args = p.parse_args()
    start = perf_counter()
    demos = np.load(args.demos)["actions"]
    if args.sensitivity:
        write(args.sensitivity, sensitivity(demos))
    rows = list(compare(demos))
    write(args.out, rows)
    for h in BUDGETS:
        for name in ("fixed", "adaptive"):
            subset = [r for r in rows if r["budget"] == h and r["planner"] == name]
            print(
                h,
                name,
                *(
                    f"{key}={sum(r[key] for r in subset) / 16384:.4f}"
                    for key in ("known", "wins", "ideal", "teacher")
                ),
            )
    print("seconds", round(perf_counter() - start, 3))
