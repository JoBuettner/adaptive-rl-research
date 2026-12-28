"""Sensitivity of the post-sweep comparison to the number of absolute gates."""

import argparse
import csv
import json
import resource
from itertools import product
from pathlib import Path
from time import perf_counter

from mechanism.panel.bounds import path
from mechanism.panel.continuation import continuation
from mechanism.panel.twostage import study


def compare(orientation, anchors):
    edges = path(orientation)
    fixed = study(edges, anchors)
    adaptive, visited = continuation(edges, anchors)
    draws = int(adaptive[-1])
    rows = []
    for h, groups in fixed.items():
        total = sum(v[2] for v in groups)
        assert draws == sum(v[1] for v in groups)
        assert total <= adaptive[h] <= draws
        rows.append(
            {
                "labels": len(edges) + 1,
                "anchors": anchors or 0,
                "orientation": "".join(map(str, orientation)),
                "budget": h,
                "draws": draws,
                "two_stage": total,
                "adaptive": int(adaptive[h]),
            }
        )
    return rows, visited


def run(root, out):
    root.mkdir(exist_ok=True, parents=True)
    records, timing = [], []
    for n, counts in ((4, (2, 3, None)), (5, (2, 3, 4, None)), (6, (2,))):
        for k, orientation in product(counts, product((0, 1), repeat=n - 1)):
            stem = "".join(map(str, orientation))
            dest = root / f"{stem}-{k or 0}.json"
            if not dest.exists():
                start = perf_counter()
                rows, visited = compare(orientation, k)
                stats = {
                    "labels": n,
                    "anchors": k or 0,
                    "orientation": stem,
                    "states": visited,
                    "seconds": round(perf_counter() - start, 4),
                    "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                }
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps((rows, stats)))
                tmp.replace(dest)
            rows, stats = json.loads(dest.read_text())
            print(dest.stem, stats["seconds"], stats["peak_kib"], flush=True)
            records.extend(rows)
            timing.append(stats)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (("depth", records), ("depth_runtime", timing)):
        with (out / f"{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.out)
