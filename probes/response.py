"""Resample just the outcome of intervention one. Does action two change?"""
from dataclasses import replace

from probes.record import BASE, run
from probes.cv import generate_world, load_config, make_policy, run_episode


class Resampled:
    def __init__(self, world):
        self.world = world
        self.scm = world.scm
        self.adjacency = world.adjacency
        self.world_id = world.world_id

    def episode_streams(self, episode, n_rounds):
        streams, policy = self.world.episode_streams(episode, n_rounds)
        other, _ = self.world.episode_streams(episode + 1, n_rounds)
        streams[1] = other[1]
        return streams, policy


def study(full, stats):
    cfg = load_config(BASE / "causalverse/configs/baselines_d4.toml", [])
    short = replace(cfg.episode, budget=2)
    indices = range(1100, 1196) if full else range(702, 704)
    stats.update(worlds=len(indices), episodes=len(indices) * 4, master_seed=301,
                 split="val", episode=0, alternate_batch_episode=1)
    for name in ("round_robin", "eig"):
        targets = changed = 0
        for index in indices:
            world = generate_world(cfg.world, "val", index, 301)
            plans = []
            for source in (world, Resampled(world)):
                records = run_episode(source, short, make_policy(name, 16))
                plans.append([f"{r['target']}{int(r['value']):+}" for r in records[1:]])
            (first, original), (same, alternate) = plans
            assert first == same
            targets += original[0] != alternate[0]  # four single-digit targets
            changed += original != alternate
            yield dict(index=index, policy=name, first=first, original=original,
                       alternate=alternate)
        stats[name] = dict(target_changes=targets, action_changes=changed)


if __name__ == "__main__":
    run("causalverse", study, "response")
