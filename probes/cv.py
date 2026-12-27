"""CausalVerse baselines plus passive and initial-data-only design controls."""
from probes.record import BASE, perf_counter, run

from causalverse.beliefs.exact_posterior import ExactDAGPosterior
from causalverse.evaluation.step_metrics import belief_metrics
from causalverse.experiments.config import load_config
from causalverse.experiments.episode import run_episode
from causalverse.policies import make_policy
from causalverse.worlds.interface import Action, Dataset, History
from causalverse.worlds.world import generate_world


class FirstThenCycle:
    """Match EIG's first action, then cover other targets in random order."""
    name = "first_cycle"

    def reset(self, spec, rng):
        self.rng = rng
        self.first = make_policy("eig", 16)
        self.first.reset(spec, rng)
        self.step = 0

    def select(self, belief, history, spec):
        if not self.step:
            first = self.first.select(belief, history, spec)
            other = [v for v in range(spec.n_vars) if v != first.target]
            self.order = [first.target, *map(int, self.rng.permutation(other))]
            self.step = 1
            return first
        target = self.order[self.step % len(self.order)]
        self.step += 1
        return Action(target, float(self.rng.choice(spec.intervention_values)))


def passive(world, cfg):
    streams, _ = world.episode_streams(0, cfg.budget + 1)
    history = History([])
    records = []
    for t, rng in enumerate(streams):
        n = cfg.samples_per_experiment if t else cfg.n_obs
        history.datasets.append(Dataset(world.scm.sample(n, rng)))
        belief = ExactDAGPosterior(world.scm.n_vars).fit(*history.stacked())
        records.append(belief_metrics(belief, world.adjacency, history.targets()))
    return records


def study(full, stats):
    cfg = load_config(BASE / "causalverse/configs/baselines_d4.toml", [])
    indices = range(1100, 1196) if full else range(702, 704)
    times = stats["policy_s"] = {}
    stats.update(master_seed=301, split="val", episode=0, worlds=len(indices))
    for index in indices:
        world = generate_world(cfg.world, "val", index, 301)
        for name in ("passive", "first_cycle", *cfg.benchmark.policies):
            start = perf_counter()
            if name == "passive":
                records = passive(world, cfg.episode)
                initial = records[0]["map_shd"]
            else:
                policy = FirstThenCycle() if name == "first_cycle" else make_policy(
                    name, cfg.benchmark.eig_mc_samples)
                records = run_episode(world, cfg.episode, policy, 0)
            times[name] = times.get(name, 0) + perf_counter() - start
            assert len(records) == 11 and records[0]["map_shd"] == initial
            if name == "first_cycle":
                first = records[1]
            if name == "eig":
                assert all(records[1][k] == first[k] for k in ("target", "value", "map_shd"))
            plan = " ".join(f"{r['target']}{int(r['value']):+}" for r in records[1:]
                            if "target" in r)
            yield dict(index=index, edges=int(world.adjacency.sum()), policy=name,
                       **{f"shd{t}": records[t]["map_shd"] for t in (0, 1, 3, 10)},
                       plan=plan)
    stats.update(episodes=len(indices) * len(times), batches_per_episode=11)
    rngs, _ = world.episode_streams(0, 11)
    start = perf_counter()
    for _ in range(5000):
        world.scm.intervene({0: 2.0}).sample(5, rngs[0])
    stats["raw_5000_batches_s"] = perf_counter() - start


if __name__ == "__main__":
    run("causalverse", study)
