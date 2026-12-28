"""Small end-to-end CPU timings for the delivered interface."""

import json
import resource
import time

import numpy as np

from .core import ROOT, catalog, make

if __name__ == "__main__":
    start = time.perf_counter()
    catalog()
    cold = time.perf_counter() - start
    rng = np.random.default_rng(59)
    start = time.perf_counter()
    score = 0
    for i in range(5000):
        ep = make(957000 + i)
        for t, r in enumerate(ep.plan):
            _, points, last = ep.step(int(rng.integers(len(r.targets))))
            score += points
            assert last == (t == 7)
    duration = time.perf_counter() - start
    out = {
        "resets": 5000,
        "decisions": 40000,
        "batch": 1,
        "workers": 1,
        "cold": cold,
        "seconds": duration,
        "decisions_per_second": 40000 / duration,
        "mean_return": score / 5000,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    print(out)
    (ROOT / "timing.json").write_text(json.dumps(out, indent=2) + "\n")
