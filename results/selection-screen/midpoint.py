"""Balanced interpolation diagnostic. No training. See plan.md and report."""
from math import sqrt, log
from itertools import combinations_with_replacement
import numpy as np
from scipy.special import ndtr, ndtri


def decide(low, high, counts, steps=96):
    """Use public readings only. Return choice and upper bound on conditional success.

    For a partially measured option with observed low l, the sum is l + N(0,1).
    All unobserved options have sum N(0,2). Within a group of equal variances,
    only the highest mean can be optimal (swap two samples to prove dominance).
    """
    n = len(low)
    u = counts.count(0)
    m = counts.count(1)
    opts, lower, upper = [], [], []
    complete = np.flatnonzero(np.array(counts)==2)
    partial = np.flatnonzero(np.array(counts)==1)
    best = np.full(n, -np.inf)
    if len(complete):
        sums = low[:,complete]+high[:,complete]
        best = sums.max(1)
        opts.append(complete[sums.argmax(1)])
        prob = ndtr(best/sqrt(2))**u
        if m:
            prob *= ndtr(best[:,None]-low[:,partial]).prod(1)
        lower.append(prob)
        upper.append(prob)
    if m:
        data = np.sort(low[:,partial], axis=1)
        opts.append(partial[low[:,partial].argmax(1)])
        # Integrate the increasing product of opposing CDFs over the leading
        # partial option's probability coordinate. Left/right rectangles bound it.
        mu = data[:, -1]
        a = ndtr(best-mu)
        start = ndtr(best/sqrt(2))**u
        if m > 1:
            start *= ndtr(best[:,None]-data[:,:-1]).prod(1)
        if not u and m==1:
            lower.append(1-a)
            upper.append(1-a)
        else:
            lo = np.empty(n)
            hi = np.empty(n)
            grid = np.arange(1,steps)/steps
            for i in range(0,n,1024):
                s = slice(i,i+1024)
                t = a[s,None] + (1-a[s,None])*grid
                v = mu[s,None]+ndtri(t)
                z = ndtr(v/sqrt(2))**u if u else np.ones_like(v)
                for j in range(m-1):
                    z *= ndtr(v-data[s,j,None])
                area = z.sum(1)
                lo[s] = (1-a[s])*(area+start[s])/steps
                hi[s] = (1-a[s])*(area+1)/steps
            lower.append(lo)
            upper.append(hi)
    if u:
        # All unseen options are exchangeable. Integrate their individual
        # winning probability directly if other partial options also exist.
        opts.append(np.full(n,counts.index(0)))
        if not m:
            rem = 1 - (lower[0] if lower else np.zeros(n))
            lower.append(rem/u)
            upper.append(rem/u)
        else:
            a = ndtr(best/sqrt(2))
            start = a**(u-1)*ndtr(best[:,None]-low[:,partial]).prod(1)
            lo = np.empty(n)
            hi = np.empty(n)
            grid = np.arange(1,steps)/steps
            for i in range(0,n,1024):
                s = slice(i,i+1024)
                t = a[s,None] + (1-a[s,None])*grid
                v = sqrt(2)*ndtri(t)
                z = t**(u-1)
                for j in partial:
                    z *= ndtr(v-low[s,j,None])
                area = z.sum(1)
                lo[s] = (1-a[s])*(area+start[s])/steps
                hi[s] = (1-a[s])*(area+1)/steps
            lower.append(lo)
            upper.append(hi)
    lo, hi = np.array(lower),np.array(upper)
    assert np.all((hi >= lo-1e-12) & (lo>=-1e-12) & (hi<=1+1e-12))
    idx = (lo+hi).argmax(0)
    return np.array(opts)[idx, np.arange(n)], hi.max(0)


def study(n=50000, seed=4197):
    rng = np.random.default_rng(seed)
    low, high = rng.normal(size=(2,n,4))
    gold = (low+high).argmax(1)
    rank = (-low).argsort(1)
    low_ranked = np.take_along_axis(low,rank,1)
    high_ranked = np.take_along_axis(high,rank,1)
    for budget in range(9):
        fixed = []
        for counts in combinations_with_replacement(range(2,-1,-1),4):
            if sum(counts)!=budget:
                continue
            pick, ub = decide(low,high,counts)
            correct = (pick==gold).astype(float)
            fixed.append((counts,correct,ub))
            print('fixed',budget,''.join(map(str,counts)),round(correct.mean(),6),round(ub.mean(),6))
        counts = (2,)*max(0,budget-4)+(1,)*min(budget,8-budget)+(0,)*max(0,4-budget)
        if budget <= 4:
            pick,_ = decide(low,high,counts)
        else:
            idx,_ = decide(low_ranked,high_ranked,counts)
            pick = rank[np.arange(n),idx]
        correct = (pick==gold).astype(float)
        assert 0<correct.sum()<=n
        best = max(fixed,key=lambda x:x[1].mean())
        delta = correct-best[1]
        # 15 fixed allocation shapes, nine adaptive values. Simultaneous
        # one-sided Hoeffding bounds using independent rows and a union bound.
        radius = sqrt(log(24/.05)/(2*n))
        gap = correct.mean()-max(x[2].mean() for x in fixed)-2*radius
        print('summary', budget, 'best-list estimate, ranking, paired gap, descriptive 95% half-width, simultaneous gap lower bound',
              *[round(x,6) for x in (best[1].mean(),correct.mean(),delta.mean(),1.96*delta.std(ddof=1)/sqrt(n),gap)])


if __name__ == '__main__':
    study()
