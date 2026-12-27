"""Measure single-process public API with actual resets. Use python.sh from repository."""
import time
START = time.perf_counter()
import argparse
import json
import os
import platform
import resource
import subprocess
from pathlib import Path
from statistics import median

from .study import LEVELS, sa
from .agents import Player

IMPORT = time.perf_counter() - START


def run(level, batch, count, mode, seed):
    assert count % batch == 0
    start = time.perf_counter()
    reset_seconds = 0.0
    transitions = episodes = 0
    totals = []
    for offset in range(0, count, batch):
        t = time.perf_counter()
        envs = [sa.get_symbolic_alchemy_level(LEVELS[level], seed=seed+offset+i)
                for i in range(batch)]
        steps = [e.reset() for e in envs]
        reset_seconds += time.perf_counter() - t
        episodes += batch
        agents = [Player('carry', f'timing/{i}') for i in range(batch)] if mode=='carry' else []
        scores = [0]*batch
        for trial in range(10):
            for step in range(20):
                for i, env in enumerate(envs):
                    if agents:
                        a = agents[i].act(steps[i].observation['symbolic_obs'], trial, step)
                    else:
                        # Legal fixed tape: use all potions on the first stone,
                        # deposit all stones, then five no-ops.
                        a = step+2 if step<12 else 1+13*(step-12) if step<15 else 0
                    steps[i] = env.step(a)
                    scores[i] += int(steps[i].reward)
                    transitions += 1
        assert all(t.last() for t in steps)
        totals.extend(scores)
    elapsed = time.perf_counter() - start
    assert transitions == episodes*200 == count*200
    return dict(level=level, mode=mode, batch=batch, seed=seed, episodes=episodes,
                transitions=transitions, trials=episodes*10, checksum=sum(totals),
                seconds=elapsed, reset_seconds=reset_seconds, sps=transitions/elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('scratch/alchemy-timing.json'))
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    rev = None
    if Path('.git').exists():
        rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    data = dict(revision=rev,
                workers=1, python=platform.python_version(), imports=IMPORT,
                affinity=len(os.sched_getaffinity(0)))
    for key in ('cpu.max', 'memory.max'):
        limit = Path('/sys/fs/cgroup') / key
        data[key] = limit.read_text().strip() if limit.exists() else None
    data['cold'] = run('rotated', 1, 1, 'carry', 909000)
    data['samples'] = []
    for j, level in enumerate(LEVELS):
        for mode in ('fixed', 'carry'):
            checksums = []
            for batch in (1, 8):
                rows = [run(level, batch, 8, mode, 910000+1000*j+8*i) for i in range(3)]
                data['samples'].extend(rows)
                checksums.append([row['checksum'] for row in rows])
                print(level, mode, batch, round(median(x['sps'] for x in rows)), flush=True)
            assert checksums[0] == checksums[1]
    data['candidate'] = run('rotated', 1, 128, 'carry', 915000)
    data.update(total_seconds=time.perf_counter()-START,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.out.write_text(json.dumps(data, indent=2)+'\n')
    print(data['candidate'])


if __name__ == '__main__':
    main()
