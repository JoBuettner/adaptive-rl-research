"""Average exact finite-prior values over freshly drawn inventory schedules."""

import csv
import gc
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from .core import ROOT, canonical, catalog, schedule
from .solve import Solver

SETTINGS = (("chain", 1), ("chain", 3), ("chain", 5), ("chain", 7), ("other", 5), ("open", 5))


@lru_cache(None)
def solver(prior):
    return Solver(catalog(prior))


def run(job):
    prior, k, seed = job
    plan = schedule(seed, k)
    values = solver(prior).game(plan).summary()
    gc.collect()
    return dict(prior=prior, k=k, seed=seed, orbit=canonical(plan).hex(), **values)


def interval(y):
    return [float(y.mean()), float(1.96 * y.std(ddof=1) / np.sqrt(len(y)))]


def summarize(rows):
    out = {}
    for prior, k in SETTINGS:
        part = [r for r in rows if r["prior"] == prior and r["k"] == k]

        def col(key, part=part):
            return np.array([r[key] / r["n"] for r in part])

        stats = {
            key: float((col(key) + 9).mean())
            for key in (
                "passive",
                "fixed",
                "revision",
                "greedy",
                "split",
                "myopic",
                "adaptive",
                "oracle",
                "late",
                "late_fixed",
                "late_revision",
                "split_late",
                "greedy_late",
            )
        }
        for c in ("fixed", "revision", "greedy", "split", "myopic", "late_fixed", "late_revision"):
            delta = col("late" if c.startswith("late") else "adaptive") - col(c)
            stats["over_" + c] = interval(delta)
            stats["wins_" + c] = int((delta > 1e-8).sum())
        stats["sacrifice"] = sum(r["sacrifice"] for r in part)
        stats["orbits"] = len({r["orbit"] for r in part})
        out[prior + str(k)] = stats
    return out


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    jobs = [
        (prior, k, 930000 + 1000 * i + j)
        for i, (prior, k) in enumerate(SETTINGS)
        for j in range(64)
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = []
        for row in pool.map(run, jobs):
            rows.append(row)
            if len(rows) % 32 == 0:
                print(len(rows), round(time.perf_counter() - start, 1), flush=True)
    with (ROOT / "values.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    out = summarize(rows)
    out["seconds"] = time.perf_counter() - start
    out["peak_child_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    (ROOT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
