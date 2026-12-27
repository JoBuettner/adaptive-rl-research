"""Paired diagnostic study against the pinned, unmodified DeepMind simulator."""
import argparse
import csv
import hashlib
import json
import platform
import resource
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from dm_alchemy import symbolic_alchemy as sa
from dm_alchemy.types import graphs
from .agents import PUBLIC, Player
from .oracle import solve

BASE = 'perceptual_mapping_randomized'
LEVELS = dict(open=BASE, bottleneck=BASE + '_with_random_bottleneck',
              rotated=BASE + '_with_rotation_and_random_bottleneck')
NAMES = PUBLIC + ('oracle',)


def chemistry(chem):
    """Evaluator only. Fingerprint all maps and the graph, independently of items."""
    graph = graphs.constraint_from_graph(chem.graph)
    fields = (chem.stone_map.latent_pos_dir.tolist(), list(chem.potion_map.dim_map),
              list(chem.potion_map.dir_map), chem.rotation.tolist(), graph)
    blocked = sum(c in ('-1', '1') for row in graph for c in row)
    return hashlib.sha256(json.dumps(fields, default=int).encode()).hexdigest()[:24], blocked


def simulate(level, seed, mode, choice_key):
    env = sa.get_symbolic_alchemy_level(LEVELS[level], seed=seed)
    t = env.reset()
    assert t.first() and set(t.observation) == {'symbolic_obs'}
    player = None if mode == 'oracle' else Player(mode, choice_key)
    returns, monotone, opening, starts = [], [], [], []
    for trial in range(10):
        assert env.trial_number == trial
        starts.append(t.observation['symbolic_obs'].tobytes())
        if mode == 'oracle':
            ceiling, plan = solve(env)
            monotone.append(solve(env, monotone=True)[0])
            assert monotone[-1] <= ceiling
        score = 0
        for step in range(20):
            obs = t.observation['symbolic_obs']
            a = plan[step] if mode == 'oracle' else player.act(obs, trial, step)
            if a:
                slot, effect = divmod(a-1, 13)
                assert 0 <= slot < 3 and not obs[5*slot+4]
                assert not effect or not obs[16+2*(effect-1)]
            if trial == 0 and step < 4:
                opening.append(a)
            t = env.step(a)
            score += int(t.reward)
            assert t.last() == (trial == 9 and step == 19)
        if mode == 'oracle':
            assert score == ceiling
        returns.append(score)
    return (returns, monotone, starts, chemistry(env._chemistry), opening,
            player.first_known if player else None)


def evaluate(task):
    level, seed, choice_key = task
    row = dict(level=level, seed=seed, choice_key=choice_key)
    ref = None
    for name in NAMES:
        scores, mono, inventories, rules, opening, known = simulate(level, seed, name, choice_key)
        if ref is None:
            ref = inventories, rules
            row.update(chemistry=rules[0], constraints=rules[1],
                       items=hashlib.sha256(b''.join(inventories)).hexdigest()[:24])
        assert ref == (inventories, rules), 'unpaired inventories or chemistry'
        row[name] = sum(scores)
        row[name+'_curve'] = ' '.join(map(str, scores))
        if name in ('passive', 'probe'):
            row[name+'_known'] = known
            row[name+'_opening'] = ' '.join(map(str, opening))
        if name == 'oracle':
            row.update(monotone=sum(mono), detours=sum(a>b for a, b in zip(scores, mono)))
            for other in PUBLIC:
                assert all(a <= b for a, b in zip(map(int, row[other+'_curve'].split()), scores))
    assert len({row[x+'_curve'].split()[0] for x in ('reset', 'sign', 'carry')}) == 1
    return row


def contrast(rows, name, fn):
    """Draw-weighted means. Cluster uncertainty by distinct chemistry."""
    vals = [fn(r) for r in rows]
    m = mean(vals)
    totals = Counter()
    for r, v in zip(rows, vals):
        totals[r['chemistry']] += v - m
    k = len(totals)
    half = 1.96 * (sum(v*v for v in totals.values())*k/(k-1))**0.5/len(rows) if k>1 else None
    return name, {'mean': m, 'half95': half}


def summarize(rows):
    names = NAMES + ('monotone', 'detours', 'probe_known', 'passive_known')
    result = dict(contrast(rows, name, lambda r: r[name]) for name in names)
    for a, b in [('carry', 'reset'), ('carry', 'reactive'), ('sign', 'reset'),
                 ('carry', 'sign'), ('probe', 'passive'), ('probe_known', 'passive_known'),
                 ('oracle', 'carry'), ('oracle', 'monotone')]:
        k, v = contrast(rows, a+'-'+b, lambda r: r[a]-r[b])
        result[k] = v
    for name in NAMES:
        curves = [list(map(int, r[name+'_curve'].split())) for r in rows]
        result[name]['curve'] = list(map(mean, zip(*curves)))
    for label, part in [('opening', slice(0, 1)), ('later', slice(1, None))]:
        def gain(r):
            return sum(map(int, r['probe_curve'].split()[part])) - sum(map(int, r['passive_curve'].split()[part]))
        k, v = contrast(rows, 'probe-passive-'+label, gain)
        result[k] = v
    result.update(draws=len(rows), unique_chemistries=len({r['chemistry'] for r in rows}),
                  unique_items=len({r['items'] for r in rows}),
                  graph_counts=dict(Counter(r['constraints'] for r in rows)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', action='store_true', help='128 draws per level instead of smoke')
    parser.add_argument('--out', type=Path, default=Path('scratch/alchemy-smoke'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    t = time.perf_counter()
    count, base = (128, 825000) if args.study else (3, 770000)
    jobs = [(level, base + i + 1000*j, f'policy-{base}-{j}-{i}')
            for j, level in enumerate(LEVELS) for i in range(count)]
    def git(*args):
        return subprocess.check_output(['git', *args], text=True).strip()
    checkout = Path('.git').exists()
    meta = dict(revision=git('rev-parse', 'HEAD') if checkout else None,
                dirty=bool(git('status', '--porcelain')) if checkout else None,
                upstream=git('-C', 'scratch/symbolic/source', 'rev-parse', 'HEAD'),
                python=platform.python_version(), workers=2, batch=1, levels=LEVELS,
                resets=len(jobs)*len(NAMES), trials=len(jobs)*len(NAMES)*10,
                transitions=len(jobs)*len(NAMES)*200)
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(evaluate, jobs))
    summary = {k: summarize([r for r in rows if r['level']==k]) for k in LEVELS}
    with (args.out/'worlds.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    meta.update(seconds=time.perf_counter()-t,
                peak_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                peak_parent_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    for name, data in [('run', meta), ('summary', summary)]:
        (args.out/(name+'.json')).write_text(json.dumps(data, indent=2)+'\n')
    print(meta)
    for k, data in summary.items():
        print(k, {name: round(data[name]['mean'], 2) for name in NAMES})


if __name__ == '__main__':
    main()
