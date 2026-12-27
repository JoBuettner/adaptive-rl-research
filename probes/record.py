"""One Linux process per upstream environment. Time imports separately."""
import argparse
import csv
import json
from pathlib import Path
import platform
import resource
import subprocess
from time import perf_counter

START = perf_counter()
BASE = Path("scratch/p12")


def run(name, study, stem=None):
    stem = stem or name
    loaded = perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path, nargs="?", default=Path("scratch/p12-smoke"))
    parser.add_argument("--study", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    start = perf_counter()
    with (args.out / f"{stem}.csv").open("w", newline="") as out:
        for i, row in enumerate(study(args.study, stats)):
            if not i:
                writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
    stats.update(loop_s=perf_counter() - start, imports_s=loaded - START,
                 peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 python=platform.python_version(), study=args.study,
                 upstream=subprocess.check_output(
                     ["git", "-C", BASE / name, "rev-parse", "HEAD"], text=True).strip())
    print(stem, stats)
    (args.out / f"{stem}.json").write_text(json.dumps(stats, indent=2) + "\n")
