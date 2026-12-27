"""Numeric, model-free controls on the upstream direct signal prediction task."""
from probes.record import perf_counter, run

import numpy as np
from boxing_gym.envs.location_finding import DirectGoal, Signal


def predict(measure, points, policy, rng):
    if policy == "constant":
        return np.ones(len(points))
    design = rng.normal(size=(16, 2))
    if policy == "grid":
        axis = np.linspace(-1.5, 1.5, 4)
        design = np.array([(x, y) for x in axis for y in axis])
    readings = []
    for i in range(16):
        if i == 8 and policy == "refine":
            # Share the first eight probes and base random offsets with random.
            design[8:] = design[np.argmax(readings)] + 0.3 * design[8:]
        readings.append(measure(design[i]))
    distances = ((points[:, None] - design) ** 2).sum(axis=2)
    return np.asarray(readings)[distances.argmin(axis=1)]


def study(full, stats):
    seeds = range(2000, 2256) if full else range(1998, 2000)
    stats.update(worlds=len(seeds), resets=0, experiments=0, experiment_s=0.0)
    for seed in seeds:
        points = np.random.default_rng([seed, 1]).normal(size=(10, 2))
        for policy in ("constant", "random", "grid", "refine"):
            # Replay identical upstream world and measurement noise across arms.
            np.random.seed(seed)
            env = Signal()
            stats["resets"] += 1
            goal = DirectGoal(env)

            def measure(x):
                start = perf_counter()
                reading, valid = env.run_experiment(str(x.tolist()))
                stats["experiment_s"] += perf_counter() - start
                stats["experiments"] += 1
                assert valid
                return reading

            pred = predict(measure, points, policy, np.random.default_rng([seed, 2]))
            truth = [env.signal_intensity(p) for p in points]
            mse, _ = goal.evaluate_predictions(list(map(str, pred)), truth)
            assert np.isclose(mse, np.mean((pred - truth) ** 2))
            yield dict(seed=seed, policy=policy, mse=mse, mae=np.mean(abs(pred - truth)),
                       max_truth=max(truth), max_prediction=max(pred))


if __name__ == "__main__":
    run("boxing-gym", study)
