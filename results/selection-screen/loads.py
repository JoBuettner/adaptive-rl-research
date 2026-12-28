"""Public linear-Gaussian Load Test pilot. Independent columns = distinct options."""
import itertools
from pathlib import Path
from math import sqrt, log
from functools import lru_cache

import numpy as np
from scipy.special import ndtr, ndtri

K, D = 4, 5
N = 10000
BUDGETS = (1, 4, 8, 12, 16, 19, 20)
MIX = (np.eye(D) + 0.6*np.roll(np.eye(D), 1, axis=1))/1.6


def posterior(goal):
    # For every subset, posterior mean is coeff @ readings. Derive conditional
    # standard deviation of the unknown score from the residual projection.
    w = np.asarray(goal)/np.linalg.norm(goal)
    mask = np.arange(2**D)[:,None] & (1 << np.arange(D)) != 0
    coeff = np.zeros(mask.shape)
    for i, row in enumerate(mask):
        coeff[i,row] = np.linalg.lstsq(MIX[row].T, w, rcond=None)[0]
    sd = np.linalg.norm(w - coeff @ MIX,axis=1)
    sd[-1] = 0.
    best = [min(np.flatnonzero(mask.sum(1)==d), key=lambda x:sd[x]) for d in range(D+1)]
    return coeff, sd, np.array(best)


@lru_cache(None)
def grid(steps):
    return ndtri((np.arange(steps)+.5)/steps)


def decode(mu, sd, steps=64):
    """Quadrature of probability each option wins, plus upper Riemann bound."""
    n,k = mu.shape
    p = np.zeros_like(mu)
    for i in range(k):
        x = mu[:,i,None]+sd[:,i,None]*grid(steps)
        z = np.ones_like(x)
        for j in range(k):
            if j == i:
                continue
            s = sd[:,j,None]
            diff = x-mu[:,j,None]
            z *= np.where(s==0,diff>=0,ndtr(diff/np.where(s==0,1.,s)))
        p[:,i] = z.mean(1)
    # Opponents' product CDF is monotone in this option's percentile.
    # Midpoint quadrature is within 1/(2*steps) by bounded variation.
    return p.argmax(1), np.minimum(1.,p.max(1)+.5/steps)


def choose(mu, counts, gain, next_test):
    # One-step increase in expected best posterior mean under each test.
    rival = np.max(np.where(np.eye(K,dtype=bool),-np.inf,mu[:,None,:]),axis=2)
    gap = abs(mu-rival)
    scale = gain[counts]
    x = gap/np.maximum(scale,1e-14)
    v = scale*np.exp(-.5*x*x)/sqrt(2*np.pi)-gap*ndtr(-x)
    arm = np.where(next_test[counts]<0,-np.inf,v).argmax(1)
    return arm, next_test[counts[np.arange(len(mu)),arm]]


def run(goal, hidden, audit):
    n = len(hidden)
    scores = hidden @ (np.array(goal)/sum(goal))
    gold = scores.argmax(1)
    tests = hidden @ MIX.T
    coeff, sd, best = posterior(goal)
    best_sd = sd[best]
    print('goal',goal,'sd by optimal count',np.round(best_sd,5))
    # Each design belongs to one option. A fixed sequence is a set. Simulate
    # every undominated count allocation on the same worlds.
    allocations = [a for a in itertools.combinations_with_replacement(range(D+1),K)
                   if sum(a) in BUDGETS]
    radius = sqrt(log((len(allocations)+len(BUDGETS))*2/.05)/(2*n))
    for b in BUDGETS:
        fixed = []
        for a in allocations:
            if sum(a)!=b:
                continue
            ix = best[list(a)]
            mu = np.einsum('nkd,kd->nk',tests,coeff[ix])
            pick, ub = decode(mu,np.broadcast_to(sd[ix],mu.shape))
            audit["fixed_"+"".join(map(str,a))] = pick.astype(np.uint8)
            fixed.append((a,(pick==gold).mean(),ub.mean()))
        first = max(fixed,key=lambda x:x[1])
        # Allocate the first pass by testing one best single condition per option.
        # Rank once. Spend extra tests in rounds on the highest ranked options.
        first_y = np.einsum('nkd,d->nk',tests,coeff[best[1]])
        rank = (-first_y).argsort(1).argsort(1)
        if b<K:
            once = np.broadcast_to(np.arange(K)<b,rank.shape).astype(int)
        else:
            once = (b//K)+(rank < b%K)
        # This ranking baseline requires the best subsets to contain the first test.
        # Choose best nested extensions instead if necessary.
        if b>=K:
            nested = [0]+[min((i for i in range(2**D) if i.bit_count()==d and
                               i & int(best[1])),key=lambda x:sd[x]) for d in range(1,D+1)]
            ids = np.array(nested)[once]
        else:
            ids = best[once]
        one_mu = np.einsum('nkd,nkd->nk',tests,coeff[ids])
        once_acc = (decode(one_mu,sd[ids])[0]==gold).mean()
        print('budget', b,'best fixed counts/accuracy',first[:2],'upper mean',round(max(f[2] for f in fixed),5),
              'once',round(once_acc,5))
        yield b, first[1], max(f[2] for f in fixed), once_acc, radius


def sequential(goal, hidden, audit):
    n = len(hidden)
    gold = (hidden @ np.asarray(goal)).argmax(1)
    tests = hidden @ MIX.T
    coeff, sd, best = posterior(goal)
    next_test = np.full(2**D,-1,dtype=int)
    gain = np.zeros(2**D)
    for i in range(2**D-1):
        j = min((j for j in range(D) if not (i>>j)&1),key=lambda j:sd[i|(1<<j)])
        next_test[i] = j
        gain[i] = sqrt(max(0.,sd[i]**2-sd[i|(1<<j)]**2))
    ids = np.zeros((n,K),dtype=int)
    public = np.zeros_like(tests)
    mu = np.zeros((n,K))
    rows = np.arange(n)
    audit["gold"] = gold.astype(np.uint8)
    audit["actions"] = np.empty((n,K*D),dtype=np.uint8)
    for b in range(1,K*D+1):
        arm, test = choose(mu,ids,gain,next_test)
        assert np.all(test>=0) and not (ids[rows,arm] & (1<<test)).any()
        audit["actions"][:,b-1] = arm*D+test
        public[rows,arm,test] = tests[rows,arm,test]
        ids[rows,arm] |= 1<<test
        mu[rows,arm] = (coeff[ids[rows,arm]]*public[rows,arm]).sum(1)
        if b in BUDGETS:
            pick = decode(mu,sd[ids])[0]
            audit[f"adaptive_{b}"] = pick.astype(np.uint8)
            yield b, (pick==gold).mean()


if __name__ == '__main__':
    data = np.random.default_rng(4198).normal(size=(N,K,D))
    for goal in [(4,3,2,1,1),(1,1,1,1,1)]:
        audit = {}
        fixed = list(run(goal,data,audit))
        for (b,f,u,o,r),(budget,a) in zip(fixed,sequential(goal,data,audit),strict=True):
            assert b==budget
            print('adaptive',budget,round(a,5),'vs fixed',round(a-f,5),'vs once',round(a-o,5),
                  'simultaneous gap lower',round(a-u-2*r,5))
        np.savez_compressed(Path(__file__).with_name(f"trace-{goal[0]}.npz"),**audit)
