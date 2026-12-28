"""Independent checks and post hoc single-revision control."""
from pathlib import Path
from env import LoadTest
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta
from loads import posterior, MIX, D, K, N, decode
from midpoint import decide
from screen import probe_values, nearest


def once(data, goal, budget, depth):
    # Precommit to the first depth tests on each option. Then spend the
    # remainder on the highest ranked options, filling one at a time.
    coeff, sd, best = posterior(goal)
    first = int(best[depth])
    subsets = [min((i for i in range(2**D) if i.bit_count()==k and
                    (i & first)==first),key=lambda i:sd[i]) for k in range(depth,D+1)]
    tests = data @ MIX.T
    rank = (-(tests @ coeff[first])).argsort(1).argsort(1)
    extra = np.clip(budget-depth*K-rank*(D-depth),0,D-depth)
    ids = np.array(subsets)[extra]
    assert (np.vectorize(int.bit_count,otypes=[int])(ids).sum(axis=1)==budget).all()
    mu = np.einsum('nkd,nkd->nk',tests,coeff[ids])
    gold = (data@goal).argmax(1)
    return (decode(mu,sd[ids])[0]==gold)


def checks():
    values = probe_values()
    assert len(values)==64
    assert np.isclose(max(r[3] for r in values),.826925)
    assert np.isclose(max(r[3] for r in values if r[1]==r[2]),.71295)
    assert nearest(np.random.default_rng(1),5,24)[0].shape==(5,2)
    assert np.array_equal(nearest(np.random.default_rng(2),10,300)[0],
                          nearest(np.random.default_rng(2),10,300)[0])
    x, y = np.random.default_rng(19).normal(size=(2,1000,4))
    # With one unmeasured endpoint, the Bayes decision picks the larger of
    # the complete sums and the incomplete sum with missing value set to 0.
    single = x+y
    single[:,3] = x[:,3]
    pick, prob = decide(x,y,(2,2,2,1))
    assert np.array_equal(pick,single.argmax(1))
    assert np.allclose(prob,ndtr(abs(single[:,:3].max(1)-single[:,3])))
    assert np.array_equal(decide(x,y,(2,2,2,2))[0],(x+y).argmax(1))
    print('Seven probes. Exact fixed',1-3/20,'rank lower (Bonferroni, 9 budgets)',
          beta.ppf(.05/9,47816,50000-47816+1))
    for goal in [(4,3,2,1,1),(1,1,1,1,1)]:
        coeff, sd, best = posterior(goal)
        w = goal/np.linalg.norm(goal)
        for i in range(2**D):
            mask = (i >> np.arange(D))&1
            assert np.all(coeff[i,mask==0]==0)
            assert np.allclose(MIX[mask==1] @ (w-coeff[i]@MIX),0)
            assert np.isclose(sd[i]**2+np.linalg.norm(coeff[i]@MIX)**2,1)
        assert np.all(np.diff(sd[best])<=1.e-10)
    r = np.random.default_rng(43)
    mu = r.normal(size=(500,K))
    sigma = r.random(size=mu.shape)
    sigma[sigma<.2] = 0
    _, ub64 = decode(mu,sigma)
    _, ub512 = decode(mu,sigma,512)
    assert np.all(ub64 >= ub512-1/512-1.e-12)
    assert np.all(ub512 >= ub64-1/64-1.e-12)
    print('Projection, replay, decoding and quadrature checks passed.')


if __name__ == '__main__':
    checks()
    data = np.random.default_rng(4198).normal(size=(N,K,D))
    for g in [(4,3,2,1,1),(1,1,1,1,1)]:
        for b in (12,16):
            for depth in range(1,b//K):
                win = once(data,g,b,depth)
                with np.load(Path(__file__).with_name(f"trace-{g[0]}.npz")) as trace:
                    seq = trace[f"adaptive_{b}"]==trace["gold"]
                delta = seq.astype(float)-win
                print(g,b,'switch after',K*depth,win.mean(),'sequential gain and paired 95% half-width',
                      round(delta.mean(),5),round(1.96*delta.std(ddof=1)/np.sqrt(N),5))

def replay():
    n = 0
    data = np.random.default_rng(4198).normal(size=(N,K,D))
    for goal in [(4,3,2,1,1),(1,1,1,1,1)]:
        with np.load(Path(__file__).with_name(f"trace-{goal[0]}.npz")) as trace:
            actions, gold = trace["actions"], trace["gold"]
            assert np.all(np.sort(actions)==np.arange(K*D))
            assert np.array_equal(gold,(data@goal).argmax(1))
            coeff, sd, _ = posterior(goal)
            for i in range(80):
                env = LoadTest(i%21,goal)
                obs = env.reset(i)
                assert obs==env.reset(i+500) and obs==env.reset(i)
                assert all(y is None for y in obs.readings)
                # Replay the stored actions with an identical hidden world.
                env._z = data[i]
                ids = np.zeros(K,dtype=int)
                for a in actions[i,:env.budget]:
                    obs,r,done = env.step(int(a))
                    assert r==0 and not done and not obs.mask[a]
                    d,j = divmod(int(a),D)
                    ids[d] |= 1<<j
                    assert np.isclose(obs.readings[a],data[i,d] @ MIX[j])
                    try:
                        env.step(int(a))
                    except ValueError:
                        pass
                    else:
                        raise AssertionError('duplicate accepted')
                assert sum(obs.mask)==K
                public = np.array([0 if x is None else x for x in obs.readings]).reshape(K,D)
                means = (coeff[ids]*public).sum(1)
                pick = int(decode(means[None],sd[ids][None])[0][0])
                if f"adaptive_{env.budget}" in trace:
                    assert pick==trace[f"adaptive_{env.budget}"][i]
                obs,r,done = env.step(K*D+pick)
                assert done and not any(obs.mask) and r==int(pick==gold[i])
                n += 1
    print(n, 'scalar test traces passed.')


if __name__ == '__main__':
    replay()
