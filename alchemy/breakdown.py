"""Exploratory difficulty breakdown of a completed run. No resampling."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

from .study import LEVELS, contrast


def analyze(folder):
    with (folder / 'worlds.csv').open() as f:
        rows = list(csv.DictReader(f))
    out = {}
    for level in LEVELS:
        for n in range(4):
            group = [r for r in rows if r['level']==level and int(r['constraints'])==n]
            if not group:
                continue
            cell = {'draws': len(group)}
            for name in ('carry', 'reset', 'sign', 'oracle', 'detours'):
                cell[name] = mean(int(r[name]) for r in group)
            for a, b in [('carry', 'reset'), ('oracle', 'monotone'), ('carry', 'sign')]:
                k, v = contrast(group, a+'-'+b, lambda r: int(r[a])-int(r[b]))
                cell[k] = v
            out[f'{level}-{n}'] = cell
    (folder / 'breakdown.json').write_text(json.dumps(out, indent=2)+'\n')


if __name__ == '__main__':
    analyze(Path(sys.argv[1]))
