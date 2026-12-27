"""Fixed public scripts for the original OpenLock finite-state simulator."""
from itertools import permutations
import random

from probes.record import perf_counter, run

import numpy as np
from openlock.envs.openlock_env import OpenLockEnv
from openlock.settings_trial import THREE_LEVER_TRIALS, FOUR_LEVER_TRIALS


def schedule(state, actions):
    # Seven position-indexed pushes in the same order as the active flags.
    active = [a for a, flag in zip(actions[:7], state[7:14], strict=True) if flag]
    return [(*pair, "push_door") for pair in permutations(active, 2)]


def study(full, stats):
    np.random.seed(19)
    random.seed(19)
    stats.update(seed=19, resets=0, steps=0, step_s=0.0, reset_s=0.0)
    for count, trials in [(3, THREE_LEVER_TRIALS), (4, FOUR_LEVER_TRIALS)]:
        for family in ("CC", "CE"):
            scenario = family + str(count)
            for layout in trials if full else trials[:1]:
                env = OpenLockEnv()
                env.use_physics = env.human_agent = False
                env.lever_index_mode = "position"
                env.initialize_for_scenario(scenario)
                env.setup_trial(scenario, 3, 30, layout, multiproc=True)
                openings, credited = [], []
                reward = 0
                for attempt in range(1, 31):
                    start = perf_counter()
                    state = env.reset()
                    stats["reset_s"] += perf_counter() - start
                    stats["resets"] += 1
                    if attempt == 1:
                        mask = "".join(map(str, state[7:14]))
                        plan = schedule(state, env.action_space)
                        assert len(plan) == count * (count - 1)
                    for step, action in enumerate(plan[attempt - 1]):
                        start = perf_counter()
                        obs, r, done, _ = env.step(env.action_map[action])
                        stats["step_s"] += perf_counter() - start
                        stats["steps"] += 1
                        reward += r
                        assert bool(done) == (step == 2)
                    env.finish_attempt()
                    if obs[-1]:
                        openings.append(attempt)
                    if env.cur_trial.solution_found[-1]:
                        credited.append(attempt)
                    if env.get_trial_success() or attempt == len(plan):
                        break
                yield dict(scenario=scenario, layout=layout, active=mask, attempts=attempt,
                           success=int(env.get_trial_success()), reward=reward,
                           opened=" ".join(map(str, openings)), credited=" ".join(map(str, credited)))


if __name__ == "__main__":
    run("OpenLock", study)
