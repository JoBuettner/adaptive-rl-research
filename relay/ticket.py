"""Decompose the cost of the first inspection. See reports/followup.md."""
import argparse
import csv
import gzip
import io
import json
import resource
import time
from pathlib import Path
from random import Random

from .analyze import summarize
from .controls import Forced, assignments, instance
from .env import Order, World
from .run import interact
from .study import revision


class Reserve(Forced):
    """Skip and withhold the second ticket, changing no feedback or reward."""
    def __init__(self):
        super().__init__(0)

    def act(self, o):
        return super().act(o._replace(tickets=o.tickets - 1))


def first_pair(n, key):
    # Rejection sampling from the same route law conditional on no depot.
    rng = Random('pair/' + key)
    while True:
        src = rng.randrange(n+1)
        gap = rng.choice((-1, 1)) if rng.getrandbits(1) else rng.randint(1, n)
        dst = (src + gap) % (n+1)
        if src and dst:
            return src, dst


def contrast(world, key, case):
    first = world.orders[0]
    if case == 'depot':
        initial = Order(0, 1, 0, 5, first.gear, 8)
        action = 2
    else:
        src, dst = first_pair(len(world.clocks)-1, key)
        initial = first._replace(src=src, dst=dst, fee=1)
        action = 1
    w = World(world.clocks, (initial,) + world.orders[1:])
    buy = interact(w, Forced(action))
    skip = interact(w, Forced(0))
    burn = interact(w, Reserve())
    assert burn.scores[0] == skip.scores[0] and burn.scans.count('0') >= 11
    if case == 'pair':
        assert buy.scores[0] == skip.scores[0] - 1
        assert buy.moves[:2] == skip.moves[:2]
    return dict(read=buy.total, skip=skip.total, burn=burn.total,
                immediate=buy.scores[0]-skip.scores[0])


def study(out):
    start = time.perf_counter()
    rev, dirty = revision()
    out.mkdir(exist_ok=True, parents=True)
    stats = {}
    count = 0
    fields = ['n', 'split', 'j', 'rep', 'case', 'read', 'skip', 'burn', 'immediate']
    with gzip.GzipFile(str(out / 'ticket.csv.gz'), 'wb', mtime=0) as zipped, \
            io.TextIOWrapper(zipped, encoding='ascii', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for n, reps in ((4, 16), (6, 4)):
            for split in ('even', 'odd'):
                conditions = {'depot': {}, 'pair': {}}
                for j, clocks in enumerate(assignments(n, split)):
                    for rep in range(reps):
                        key = f'ticket-v1/{n}/{split}/{j}/{rep}'
                        world = instance(clocks, key)
                        for case, groups in conditions.items():
                            row = contrast(world, key, case)
                            groups.setdefault(clocks[1:], []).append(row)
                            writer.writerow(dict(n=n, split=split, j=j, rep=rep, case=case, **row))
                            count += 3
                for case, groups in conditions.items():
                    cell = {x: summarize(groups, x) for x in ('read', 'skip', 'burn', 'immediate')}
                    for a, b in [('read', 'skip'), ('read', 'burn'), ('skip', 'burn')]:
                        cell[a+'-'+b] = summarize(groups, a, b)
                    stats[f'{n}-{split}-{case}'] = cell
                    print(n, split, case, cell['read-skip'], flush=True)
    data = dict(revision=rev, dirty=dirty, trial_starts=count, episodes=count*12,
                transitions=count*36, workers=1, batch=1, seconds=time.perf_counter()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, results=stats)
    (out / 'ticket.json').write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('scratch/ticket'))
    study(parser.parse_args().out)
