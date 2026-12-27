"""One-worker throughput, including resets and immutable observation creation."""
import time
IMPORT_START = time.perf_counter()

import argparse
import json
import os
import platform
import resource
import sys
from pathlib import Path
from statistics import median

from .agents import Player
from .env import Trial, draw
from .run import run
from .study import revision

IMPORT_SECONDS = time.perf_counter() - IMPORT_START


def bench(n, count, batch, mode):
    """Lockstep independent scalar trials. Raw reuses tapes, loop regenerates them."""
    fixtures = [draw(n, 12, 'even', f'bench/{n}/{i}') for i in range(batch)]
    checksum = steps = starts = episodes = 0
    start = time.perf_counter()
    for offset in range(0, count, batch):
        if mode == 'loop':
            worlds = [draw(n, 12, 'even', f'bench/{n}/{offset+i}') for i in range(batch)]
            agents = [Player('active') for _ in worlds]
        else:
            worlds = fixtures
        envs = list(map(Trial, worlds))
        starts += len(envs)
        for t in range(36):
            for i, env in enumerate(envs):
                obs = env.obs
                action = agents[i].act(obs) if mode == 'loop' else (t % 2 if obs.phase or obs.tickets else 0)
                result = env.step(action)
                if mode == 'loop':
                    agents[i].learn(obs, action, result.reward)
                steps += 1
                episodes += result.episode_end
                checksum += result.reward
        assert all(e.obs is None for e in envs)
    seconds = time.perf_counter() - start
    assert (starts, episodes, steps) == (count, count*12, count*36)
    return dict(seconds=seconds, steps_per_second=steps/seconds, trial_starts=starts,
                episodes=episodes, transitions=steps, checksum=checksum)


def limit(name):
    path = Path('/sys/fs/cgroup') / name
    return path.read_text().strip() if path.exists() else None


def measure(count, repeats):
    t = time.perf_counter()
    rev, dirty = revision()
    result = dict(revision=rev, dirty=dirty, python=sys.version, system=platform.system(),
                  cpu_max=limit('cpu.max'), memory_max=limit('memory.max'),
                  affinity=len(os.sched_getaffinity(0)), workers=1, import_seconds=IMPORT_SECONDS,
                  compile='none', sizes={})
    for n in (4, 6):
        cold = time.perf_counter()
        run(draw(n, 12, 'even', 'cold'), 'active', 'cold')
        data = dict(first_trial_seconds=time.perf_counter()-cold, cases=[])
        for mode in ('raw', 'loop'):
            for batch in (1, 32, 128):
                samples = [bench(n, count, batch, mode) for _ in range(repeats)]
                med = median(x['steps_per_second'] for x in samples)
                data['cases'].append(dict(mode=mode, batch=batch, median_sps=med, samples=samples))
                print(n, mode, batch, round(med), flush=True)
        assert len({c['samples'][0]['checksum'] for c in data['cases'] if c['mode']=='loop'}) == 1
        result['sizes'][n] = data
    result.update(seconds=time.perf_counter()-t, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('scratch/timing.json'))
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = measure(128, 1) if args.quick else measure(1024, 3)
    args.out.write_text(json.dumps(data, indent=2) + '\n')
