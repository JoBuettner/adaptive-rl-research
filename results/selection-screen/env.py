"""Small public interface for Load Test. No Gym or SciPy required."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Observation:
    weights: tuple
    budget_left: int
    # None denotes unmeasured, never confused with a zero reading.
    readings: tuple
    mask: tuple


class LoadTest:
    """One new independent world per reset. No repeated tests or early answer."""

    def __init__(self, budget=12, weights=(4,3,2,1,1), options=4):
        w = np.asarray(weights,dtype=float)
        if w.ndim!=1 or len(w)<3 or not np.isfinite(w).all() or np.any(w<=0):
            raise ValueError('Specify at least three positive weights')
        if type(options)!=int or options<2:
            raise ValueError('Need at least two options')
        if type(budget)!=int or not 0<=budget<=options*len(w):
            raise ValueError('Invalid test budget')
        self.weights = tuple(map(float,w/w.sum()))
        self.options = options
        self.budget = budget
        self.tests = options*len(w)
        self._done = True

    def _public(self):
        active = not self._done
        mask = tuple(active and self._left>0 and v is None for v in self._readings)
        mask += (active and self._left==0,)*self.options
        return Observation(self.weights,self._left,tuple(self._readings),mask)

    def reset(self, seed=None):
        self._z = np.random.default_rng(seed).standard_normal((self.options,len(self.weights)))
        self._readings = [None]*self.tests
        self._left = self.budget
        self._done = False
        return self._public()

    def step(self, action):
        if self._done:
            raise RuntimeError('Reset before acting')
        if not isinstance(action,(int,np.integer)) or not 0<=action<self.tests+self.options:
            raise ValueError('Invalid action')
        if not self._public().mask[action]:
            raise ValueError('Unavailable action')
        reward = 0
        if action<self.tests:
            d,j = divmod(int(action),len(self.weights))
            self._readings[action] = float((self._z[d,j]+.6*self._z[d,(j+1)%len(self.weights)])/1.6)
            self._left -= 1
        else:
            self._done = True
            reward = int(action-self.tests==np.argmax(self._z@self.weights))
        return self._public(), reward, self._done


if __name__ == '__main__':
    env = LoadTest()
    obs = env.reset(seed=51)
    for probe in (0,5,10,15,2,7,12,17,1,6,11,16):
        obs, _, _ = env.step(probe)
        print('Test',divmod(probe,5),'result',round(obs.readings[probe],3))
    answer = np.array([obs.readings[i] for i in range(0,20,5)]).argmax()
    print('Simple first-reading choice',answer,'reward',env.step(env.tests+answer)[1])
