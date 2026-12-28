"""Small development comparisons, independent of upstream packages. See plan.md."""
from itertools import product
from math import sqrt
import numpy as np


def wilson(p, n):
    z = 1.96
    d = 1 + z*z/n
    x = (p + z*z/(2*n))/d
    e = z * sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return (x-e, x+e)


def nearest(rng, n, pool):
    """Huang et al. TALSynth. Integrate out unused GP outputs by marginalization."""
    wins = np.zeros((n, 2), dtype=bool)
    missing = 0
    for i in range(n):
        context = rng.integers(5, 20)
        total = context + pool + 1
        # After taking one mandatory context point of each kind, remaining
        # labels are an exchangeable shuffle of the original iid extra labels.
        option = np.r_[np.arange(4), rng.integers(4, size=total-4)]
        x = rng.random(total)
        dist = abs(x - x[-1])
        positions = np.arange(total)
        picked = []
        for mask in (positions < context, (positions >= context) & (positions < total-1)):
            ok = (option[None, :] == np.arange(4)[:, None]) & mask
            idx = np.where(ok, dist, np.inf).argmin(axis=1)
            if picked:
                # Missing option has no query. Keep its context estimate.
                missing += int(not ok.any(axis=1).all())
                idx = np.where(ok.any(axis=1), idx, picked[0])
            picked.append(idx)
        points = x[np.stack([*picked, np.full(4, total-1)], axis=1)]
        scale = rng.uniform(.25, 1., size=(4, 1, 1))
        var = rng.uniform(.1, 1.1, size=(4, 1, 1))
        diff = (points[:, None, :] - points[:, :, None]) / scale
        covariance = var*np.exp(-.5*diff**2) + .01**2 * np.eye(3)
        y = (np.linalg.cholesky(covariance) @ rng.standard_normal((4, 3, 1)))[:, :, 0]
        same = picked[0] == picked[1]
        y[same, 1] = y[same, 0]
        winner = y.argmax(axis=0)
        wins[i] = winner[:2] == winner[2]
    return wins, missing


def probe_values():
    """bedrl sequential_probes. Compute joint masses for every policy tree."""
    p = np.array([[.50,.97,.50,.97], [.80,.97,.97,.50],
                  [.80,.03,.97,.03], [.97,.97,.03,.03]])
    likelihood = np.stack((1-p, p))
    rows = []
    for first, dark, lit in product(range(4), repeat=3):
        mass = np.array([.25 * likelihood[a,:,first] * likelihood[b,:,(dark,lit)[a]]
                         for a,b in product(range(2), repeat=2)])
        assert np.allclose(mass.sum(axis=0), .25)
        acc = mass.max(axis=1).sum()
        info = (mass * np.log(4*mass / mass.sum(axis=1, keepdims=True))).sum()
        rows.append((first, dark, lit, float(acc), float(info)))
    return rows


if __name__ == '__main__':
    rows = probe_values()
    for name, group in [('fixed', [r for r in rows if r[1]==r[2]]), ('adaptive',rows)]:
        for i in (3,4):
            print(name, ('accuracy','information')[i-3], max(group, key=lambda x:x[i]))
    rng = np.random.default_rng(4196)
    for pool in [300,24]:
        wins, absent = nearest(rng, 20000, pool)
        print('TAL pool',pool,'missing at least one option',absent)
        for tag,w in zip(('context','fixed nearest'),wins.T):
            print(tag, w.sum(), len(w), w.mean(), *wilson(w.mean(),len(w)))
        d = wins[:,1].astype(float) - wins[:,0]
        print('paired change vs context, mean and 95% half-width',d.mean(),1.96*d.std(ddof=1)/sqrt(len(d)))
