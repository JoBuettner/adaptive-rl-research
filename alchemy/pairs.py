"""Value of looking beyond the current trial with one hidden binary distinction."""

import csv
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

from .oracle import solve
from .tables import LEVELS, sa, seed_draw

ROOT = Path("scratch/chem")


def transitions(db, m, g):
    return db["trans"][g, :8, :6][:, db["colors"][m].argsort()]


def problem(t, st, c):
    return " ".join(map(str, [len(st), *np.ravel(t), *np.hstack((st, c)).ravel()])) + "\n"


def compute(lines, cap=12):
    output = subprocess.run(
        [ROOT / "pair", str(cap)], input="".join(lines), text=True, capture_output=True, check=True
    )
    return np.fromstring(output.stdout, sep=" ", dtype=int).reshape(-1, 4)


def compare(values):
    safe, info, o1, o2 = values.T
    assert (np.maximum(safe, info) <= o1 + o2).all()
    greedy = upper = known = 0
    for s, i, o in zip(safe[::-1], info[::-1], (o1 + o2)[::-1]):
        greedy = i + known if i >= s else s + greedy
        upper = max(s + upper, i + known) if i >= 0 else s + upper
        known += o
    assert 0 <= greedy <= upper <= known
    return greedy / 2, upper / 2, known / 2


def spend(values):
    score = 0
    for t, (s, i, _, _) in enumerate(values):
        if i >= 0 and i >= s - (2 if t + 1 < len(values) else 0):
            return (score + i + values[t + 1 :, 2:].sum()) / 2
        score += s
    return score / 2


def main():
    start = time.perf_counter()
    db = dict(np.load(ROOT / "tables.npz"))
    rng = np.random.default_rng(5011)
    summary = {}
    for kind in ["map", "graph"]:
        lines, rows = [], []
        for seed in range(881000, 882024):
            m, _, g, _, x, c = seed_draw(seed, db)
            first = transitions(db, m, g)
            diff = db["difficulty"]
            if kind == "map":
                other = first[:, [2, 3, 0, 1, 4, 5]]
            else:
                alt = np.flatnonzero((diff == diff[g]) & (np.arange(109) != g))
                other = transitions(db, m, rng.choice(alt)) if len(alt) else first
            lines.append(problem([first, other], x, c))
            rows.append({"seed": seed, "constraints": diff[g]})
        for cap in (1, 2, 4, 12):
            raw = compute(lines, cap).reshape(len(rows), 10, 4)
            for row, vals in zip(rows, raw):
                a, b, o = compare(vals)
                trial = spend(vals)
                assert trial <= b
                row[f"preview{cap}"] = b - a
                row[f"spend{cap}"] = trial - a
        for j, (row, values) in enumerate(zip(rows, raw)):
            a, b, o = compare(values)
            row.update(myopic=a, preview=b, oracle=o)
            for name, col in zip(["safe2", "experiment2", "oracleA", "oracleB"], values.T):
                row[name] = " ".join(map(str, col))
            if j < 10:
                env = sa.get_symbolic_alchemy_level(LEVELS["rotated"], seed=row["seed"])
                env.reset()
                for val in values[:, 2]:
                    score, plan = solve(env)
                    assert val == score == sum(env.step(a).reward for a in plan)
        with (ROOT / f"{kind}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        gains = np.array([r["preview"] - r["myopic"] for r in rows])
        safe, info = raw[:, :, 0], raw[:, :, 1]
        summary[kind] = dict(
            n=len(rows),
            unavailable=int((info < 0).sum()),
            costly=int(((info >= 0) & (info < safe)).sum()),
            ties=int((info == safe).sum()),
            profitable=int((info > safe).sum()),
            better=int((gains > 0).sum()),
            gain=float(gains.mean()),
            half95=float(1.96 * gains.std(ddof=1) / np.sqrt(len(gains))),
            maximum=float(gains.max()),
            **{k: float(np.mean([r[k] for r in rows])) for k in ("myopic", "preview", "oracle")},
        )
        print(kind, summary[kind], flush=True)
    summary.update(
        seconds=time.perf_counter() - start,
        child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    (ROOT / "pairs.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
