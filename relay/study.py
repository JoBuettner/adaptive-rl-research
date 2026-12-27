"""Generate paired raw results. Smoke mode never draws combination validation."""
import argparse
import csv
import gzip
import io
import json
import platform
import resource
import subprocess
import time
from pathlib import Path
from statistics import mean

from .agents import PUBLIC, PRIVILEGED
from .controls import Forced, Histogram, Monitor, assignments, fit, instance, triangle
from .env import World, Order
from .run import interact, run

MATCHED = ('timed', 'fixed', 'premium')
REGULAR = tuple(x for x in PUBLIC + PRIVILEGED if x not in MATCHED)
FITS = (0, 1, 2)
REPS = {4: 8, 6: 2}
VERSION = 'relay-v1'


def revision():
    def git(*args):
        return subprocess.check_output(['git', *args], text=True).strip()
    try:
        return git('rev-parse', 'HEAD'), bool(git('status', '--porcelain'))
    except (OSError, subprocess.CalledProcessError):
        return 'unavailable', None


def collect(world, key, fits):
    row = {}
    for name in REGULAR:
        if name == 'active':
            player = Monitor()
            record = interact(world, player)
            row.update(novel=player.novel, certain=player.certain,
                       moves=record.moves, scans=record.scans)
        else:
            record = run(world, name, key)
        row[name] = record.total
        row[name + '_count'] = 12 - record.scans.count('0')
        if name in ('active', 'reset', 'never', 'oracle', 'simple', 'blind'):
            row[name + '_curve'] = ' '.join(map(str, record.scores))
        assert -10 <= record.total <= 204 and row[name + '_count'] <= 2

    learned = [interact(world, Histogram(counts=counts)).total for counts in fits]
    row.update({f'fit{i}': x for i, x in enumerate(learned)})
    row['histogram'] = mean(learned)
    matched = World(world.clocks, tuple(o._replace(fee=4) for o in world.orders))
    for name in MATCHED:
        record = run(matched, name, key)
        assert all(record.scans[i:i+6].count('0') == 5 for i in (0, 6))
        row[name] = record.total
        row[name + '_scans'] = record.scans

    o = world.orders[0]
    row['depot'] = int(0 in (o.src, o.dst))
    row['case'] = int(row['depot'] and o.bounty == 8 and o.fee == 5)
    row['repeat'] = int(any((x.src, x.dst, x.shift) == (o.src, o.dst, o.shift)
                            and x.bounty == 8 for x in world.orders[1:]) and row['case'])
    row['first_price'] = o.fee
    row['first_value'] = o.bounty
    row['first_scan'] = int(row['scans'][0] != '0')
    # Matched initial cue, ordinary subsequent orders. No future order shown.
    for h in (1, 12):
        initial = Order(0, 1, 0, 5, o.gear, 8)
        altered = World(world.clocks, (initial,) + world.orders[1:h])
        active = interact(altered, Monitor())
        row[f'buy{h}'] = int(active.scans[0] == '2')
        for action, label in ((0, 'skip'), (2, 'read')):
            result = interact(altered, Forced(action))
            row[label + str(h)] = result.total
            if active.scans[0] == str(action):
                assert active == result
    return row


def generate(out, smoke):
    start = time.perf_counter()
    rev, dirty = revision()
    out.mkdir(exist_ok=True, parents=True)
    metadata = dict(revision=rev, dirty=dirty, version=VERSION, smoke=smoke,
                    python=platform.python_version(), workers=1, batch=1,
                    fit_seeds=FITS, sizes={}, started=time.strftime('%FT%TZ', time.gmtime()))
    writer = None
    with gzip.GzipFile(str(out / 'trials.csv.gz'), 'wb', mtime=0) as zipped, \
            io.TextIOWrapper(zipped, encoding='ascii', newline='') as stream:
        for n in REPS:
            t = time.perf_counter()
            fits = [fit(n, seed) for seed in FITS]
            train_seconds = time.perf_counter() - t
            training = len(FITS) * (4 ** n // 2)
            rows = 0
            tapes = set()
            reps = 1 if smoke else REPS[n]
            for split in (('even',) if smoke else ('even', 'odd')):
                for j, clocks in enumerate(assignments(n, split)):
                    if smoke and j >= 8:
                        break
                    diagnostics = {}
                    for connected, label in ((True, 'link'), (False, 'control')):
                        acc, loss, hits = triangle(clocks, connected)
                        diagnostics.update({label: acc, label + '_loss': loss, label + '_hits': hits})
                    for rep in range(reps):
                        key = f'{"smoke" if smoke else VERSION}/{n}/{split}/{j}/{rep}'
                        world = instance(clocks, key)
                        tapes.add(world.orders)
                        data = dict(n=n, split=split, j=j, clocks=''.join(map(str, clocks[1:])),
                                    rep=rep, **diagnostics, **collect(world, key, fits))
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=data, lineterminator='\n')
                            writer.writeheader()
                        writer.writerow(data)
                        rows += 1
            # Accounting includes the two partial triangle prefixes per rule.
            full = training + rows * (len(REGULAR) + len(FITS) + len(MATCHED) + 3)
            partial = 2 * rows // reps
            stats = dict(instances=rows, repetitions=reps, unique_tapes=len(tapes),
                         training_trials=training, training_seconds=train_seconds,
                         trial_starts=full + 3 * rows + partial,
                         episode_starts=12 * full + 3 * rows + 3 * partial,
                         transitions=36 * full + 9 * rows + 6 * partial,
                         seconds=time.perf_counter() - t)
            metadata['sizes'][n] = stats
            print(n, stats, flush=True)
    metadata.update(seconds=time.perf_counter() - start,
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out / 'study.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation', action='store_true', help='run the full registered census')
    parser.add_argument('--out', type=Path, default=Path('scratch/smoke'))
    args = parser.parse_args()
    generate(args.out, not args.validation)
