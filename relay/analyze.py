"""Analyze trials at the rule level. No dependencies or evaluation reruns."""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev, variance

from .controls import assignments, instance
from .study import REGULAR, MATCHED, FITS, REPS, VERSION

CONTRASTS = [('active', name) for name in
             ('reset', 'blind', 'never', 'simple', 'myopic', 'rush', 'cheap', 'express',
              'tariff', 'script', 'hits', 'histogram', 'replay')]
CONTRASTS += [('never', 'never_reset'), ('never', 'pair'), ('oracle', 'greedy'),
              ('oracle', 'active'), ('timed', 'fixed'), ('timed', 'premium'),
              ('read1', 'skip1'), ('read12', 'skip12'), ('link', 'control'),
              ('control_loss', 'link_loss')]


def summarize(groups, a, b=None):
    """Mean of within-rule means, rule intervals and census Monte Carlo intervals."""
    by_rule = {}
    variances = []
    for clocks, rows in groups.items():
        diffs = [float(r[a]) - (float(r[b]) if b else 0) for r in rows]
        by_rule[clocks] = mean(diffs)
        if len(diffs) > 1:
            variances.append(variance(diffs) / len(diffs))
    m = mean(by_rule.values())
    n = len(groups)
    se = stdev(by_rule.values()) / math.sqrt(n)
    # Sensitivity: keep both orientations of a reflected rule in one cluster.
    residuals = Counter()
    for c, x in by_rule.items():
        residuals[min(c, c[::-1])] += x - m
    k = len(residuals)
    cluster_se = math.sqrt(k / (k-1) * sum(v*v for v in residuals.values())) / n
    result = dict(mean=m, low=m-1.96*se, high=m+1.96*se,
                  reflection_halfwidth=1.96*cluster_se)
    if variances:
        result['census_halfwidth'] = 1.96 * math.sqrt(sum(variances)) / n
    return {key: round(x, 6) for key, x in result.items()}


def analyze(groups):
    rows = [r for reps in groups.values() for r in reps]
    out = dict(worlds=len(groups), tapes=len(rows))
    out['scores'] = {name: summarize(groups, name) for name in REGULAR + MATCHED +
                     ('histogram', 'read1', 'skip1', 'read12', 'skip12', 'link',
                      'control', 'link_loss', 'control_loss')}
    out['diff'] = {f'{a}-{b}': summarize(groups, a, b) for a, b in CONTRASTS}
    out['fits'] = [mean(int(r[f'fit{i}']) for r in rows) for i in FITS]
    out['fit_sd'] = stdev(out['fits'])
    out['rates'] = {field: mean(int(r[field]) for r in rows) for field in rows[0]
                    if field.endswith('_count') or field in
                    ('case', 'repeat', 'first_scan', 'buy1', 'buy12', 'certain', 'novel')}
    out['first'] = {}
    for value in (4, 8, 16):
        for price in (1, 4, 5):
            subset = [r for r in rows if int(r['first_value']) == value and int(r['first_price']) == price]
            if subset:
                out['first'][f'{value}/{price}'] = [len(subset), sum(int(r['first_scan']) for r in subset)]
    out['curves'] = {}
    for field in rows[0]:
        if field.endswith('_curve'):
            curves = [list(map(int, r[field].split())) for r in rows]
            assert all(len(c) == 12 and sum(c) == int(r[field[:-6]]) for c, r in zip(curves, rows))
            out['curves'][field[:-6]] = [round(mean(v), 4) for v in zip(*curves)]
    for name in MATCHED + ('active',):
        field = 'scans' if name == 'active' else name + '_scans'
        out['curves'][field] = [round(mean(x != '0' for x in v), 4)
                                for v in zip(*(r[field] for r in rows))]
    for label in ('link', 'control'):
        subset = [r[0] for r in groups.values() if r[0][label + '_hits'] == '2']
        out[label + '_two_hits'] = [len(subset), mean(float(r[label]) for r in subset) if subset else None]
    out['extremes'] = {}
    for name, f in [('worst', min), ('best', max)]:
        row = f(rows, key=lambda r: int(r['active']))
        out['extremes'][name] = {k: row[k] for k in ('clocks', 'j', 'rep', 'active', 'oracle',
                                                      'reset', 'active_curve', 'scans', 'moves')}
    out['active_beats_reset'] = mean(int(r['active']) > int(r['reset']) for r in rows)
    return out


def audit(n, split, groups):
    expected = list(assignments(n, split))
    assert len(groups) == len(expected)
    # Check every (n-1)-factor marginal, not just individual factor coverage.
    for i in range(n):
        projected = Counter(c[:i] + c[i+1:] for c in groups)
        assert len(projected) == 4**(n-1) and set(projected.values()) == {2}
    for c, rows in groups.items():
        assert sorted(int(r['rep']) for r in rows) == list(range(REPS[n]))
        for r in rows:
            assert (0,) + tuple(map(int, c)) == expected[int(r['j'])]
    return dict(reflection=len({min(c, c[::-1]) for c in groups}),
                unordered=len({''.join(sorted(c)) for c in groups}))


def main(path):
    meta = json.loads((path / 'study.json').read_text())
    cells = defaultdict(lambda: defaultdict(list))
    with gzip.open(path / 'trials.csv.gz', 'rt') as stream:
        for r in csv.DictReader(stream):
            cells[int(r['n']), r['split']][r['clocks']].append(r)
    result = {}
    if not meta['smoke']:
        assert set(cells) == {(n, split) for n in REPS for split in ('even', 'odd')}
        for n in REPS:
            even, odd = (cells[n, split] for split in ('even', 'odd'))
            assert not set(even) & set(odd)
            assert not {tuple(sorted(c)) for c in even} & {tuple(sorted(c)) for c in odd}
            # Exact duplicate tape check against fitting and pilot instances.
            familiar = list(assignments(n, 'even'))
            training = {instance(c, f'fit/{n}/{s}/{j}').orders
                        for j, c in enumerate(familiar) for s in FITS}
            training.update(instance(familiar[0], f'dev/{n}/{j}').orders for j in range(500))
            val = {instance(familiar[0], f'{VERSION}/{n}/{split}/{j}/{rep}').orders
                   for split in ('even', 'odd') for j in range(len(familiar)) for rep in range(REPS[n])}
            assert len(val) == len(familiar)*2*REPS[n] and not training & val
    for (n, split), groups in cells.items():
        cell = analyze(groups)
        if not meta['smoke']:
            cell['audit'] = audit(n, split, groups)
        result[f'{n}-{split}'] = cell
        print(n, split, 'worlds', len(groups), 'active', cell['scores']['active'])
    (path / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    main(parser.parse_args().path)
