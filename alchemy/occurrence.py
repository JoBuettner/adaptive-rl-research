"""Evaluator-only search for a particular information opportunity in natural play."""

import csv
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from .pairs import compute, problem, transitions

ROOT = Path("scratch/acquire")


def opportunities(db, m, g):
    """Two high stones. Both can reach gold. Only one can be lowered on the other axis."""
    t = transitions(db, m, g)
    colors = db["colors"][m]
    for x, y in combinations(range(3), 2):
        sx, sy = 7 ^ (1 << x), 7 ^ (1 << y)
        a, b = int(colors[2 * x]), int(colors[2 * y])
        if t[sx, a ^ 1] != 7 or t[sy, b ^ 1] != 7:
            continue
        if (t[sy, a] == sy) == (t[sx, b] == sx):
            continue
        alt = t.copy()
        alt[:, [a, a ^ 1, b, b ^ 1]] = t[:, [b, b ^ 1, a, a ^ 1]]
        yield sx, sy, a, b, alt


def scan(db, d, i, trace, lines, owners):
    m, g = d["m"][i], d["g"][i]
    t = transitions(db, m, g)
    names = [
        "support",
        "future_subset",
        "alive_start",
        "reached",
        "alive_reached",
        "only_vial",
        "only_vial_alive",
        "strict",
        "selected",
        "beneficial_next",
        "net_next",
    ]
    row = dict.fromkeys(names, 0)
    row.update(seed=int(d["seeds"][i]), constraints=int(db["difficulty"][g]))
    for sx, sy, a, b, alt in opportunities(db, m, g):
        alive = True
        for trial in range(9):
            st = d["x"][i, trial].tolist()
            ct = d["c"][i, trial].copy()
            flags = set()
            for step in range(15):
                if sx in st and sy in st and ct[a] + ct[b] > 0:
                    if step == 0:
                        flags.add("support")
                        if alive:
                            flags.add("alive_start")
                        later = d["x"][i, trial + 1 :]
                        future = d["c"][i, trial + 1 :]
                        pair = (later == sx).any(1) & (later == sy).any(1)
                        if any(
                            ct[p] > 0 and (pair & (future[:, p ^ 1] == 1)).any() for p in (a, b)
                        ):
                            flags.add("future_subset")
                        lines.append(problem([t, alt], later[:1], future[:1]))
                        owners.append((i, trial, sx, sy, a, b, int(alive)))
                    flags.add("reached")
                    if alive:
                        flags.add("alive_reached")
                    if ct.sum() == 1:
                        flags.add("only_vial")
                        if alive:
                            flags.add("only_vial_alive")
                            if st.count(8) == 1:
                                flags.add("strict")
                action = int(trace[trial * 15 + step])
                if action == 21:
                    break
                slot, col = divmod(action, 7)
                old = st[slot]
                assert old != 8
                if col == 6:
                    st[slot] = 8
                else:
                    assert ct[col] > 0
                    if (
                        alive
                        and sx in st
                        and sy in st
                        and col in (a, b)
                        and old in (sx, sy)
                        and t[old, col] != alt[old, col]
                    ):
                        flags.add("selected")
                    alive = alive and t[old, col] == alt[old, col]
                    st[slot] = int(t[old, col])
                    ct[col] -= 1
            for name in flags:
                row[name] += 1
    return row


def equivalence(db):
    # The visible coordinates and rewards identify the stone map and rotation
    # as a set. With those fixed compare every labeled graph transition.
    codes = {}
    for view in db["view"].reshape(-1, 9, 7):
        key = tuple(sorted(tuple(v) for v in view[:8]))
        codes[key] = codes.get(key, 0) + 1
    unique = [set(), set()]
    for m in range(48):
        for g in range(109):
            t = transitions(db, m, g)
            unique[int((m + g) % 4 == 0)].add(t.tobytes())
    return {
        "view_sets": len(codes),
        "max_multiplicity": max(codes.values()),
        "labeled_train": len(unique[0]),
        "labeled_held": len(unique[1]),
        "common_transitions": len(unique[0] & unique[1]),
    }


def main():
    start = time.perf_counter()
    db = dict(np.load("scratch/chem/tables.npz"))
    d = dict(np.load(ROOT / "field.npz"))
    traces = np.concatenate([np.load(ROOT / f"trace-{i}.npy") for i in range(0, len(d["m"]), 64)])
    lines, owners = [], []
    rows = [scan(db, d, i, trace, lines, owners) for i, trace in enumerate(traces)]
    values = compute(lines)
    assert len(owners) == len(values)
    with (ROOT / "candidates.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "seed",
                "trial",
                "stone1",
                "stone2",
                "color1",
                "color2",
                "alive",
                "safe2",
                "experiment2",
                "oracleA",
                "oracleB",
                "information",
            ]
        )
        for (i, k, sx, sy, a, b, alive), (s, e, u, v) in zip(owners, values, strict=True):
            info = (u + v - max(s, e)) / 2
            assert info >= 0
            rows[i]["beneficial_next"] += int(info > 0)
            rows[i]["net_next"] += int(info > 0.5)
            writer.writerow([rows[i]["seed"], k + 1, sx, sy, a, b, alive, s, e, u, v, info])
    with (ROOT / "occurrence.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        k: [sum(row[k] for row in rows), sum(row[k] > 0 for row in rows)]
        for k in rows[0]
        if k not in ("seed", "constraints")
    }
    summary.update(equivalence=equivalence(db), seconds=time.perf_counter() - start)
    print(summary)
    (ROOT / "occurrence.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
