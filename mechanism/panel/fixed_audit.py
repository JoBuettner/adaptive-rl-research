"""Independent public layouts. Contrast greedy experiments with *all* fixed lists."""

import argparse
import csv
import json
import resource
import subprocess
from functools import cache
from pathlib import Path
from time import perf_counter

from mechanism.panel.bounds import observations, plan, tours
from mechanism.panel.core import Config, generate
from mechanism.panel.play import play
from mechanism.panel.prior import Prior, choose_script, controller, deploy, winning
from mechanism.panel.validation import latent_index, shape
from mechanism.types import set_input, trigger


def exhaustive(exe, prior, targets, h):
    routes = [tours(tuple(p for p in range(4) if j & (1 << p))) for j in range(16)]
    data = observations(prior, targets)
    header = [len(prior.queries), h, len(data)]
    for cost, paths in routes:
        header.extend((cost, sum(1 << tour[-1] for tour in paths if tour)))
    payload = " ".join(map(str, header + data.tolist()))
    result = subprocess.check_output(
        [exe.resolve()], input=payload, text=True, timeout=300
    )
    best, subset, last, count = map(int, result.split())
    points = 0
    for i in range(0, len(prior.queries), 4):
        points |= (subset >> i) & 15
    tour = next(t for t in routes[points][1] if last < 0 or t[-1] == last % 4)
    script = plan(subset, tour, None if last < 0 else last)
    score = winning(prior, targets, script, "fixed", h)
    assert score.bit_count() == best
    return score, script, count


def prefix(script):
    """Stop the public script after the first experiment ending at or after step four."""
    xy = spent = 0
    for i, q in enumerate(script):
        spent += 1 + (xy ^ (q % 4)).bit_count()
        xy = q % 4
        if spent >= 4:
            return script[: i + 1]
    return script


def continuation(prior, targets, initial, horizon):
    """Exact success mask and public policy after the forced prefix.

    This is the single-order Bellman calculation used in the path censuses,
    here visiting only states reachable by a short deadline.
    """

    @cache
    def best(b, xy, h):
        _, neg = deploy(b, targets, xy, h)
        wins, action = b & targets[-neg], None
        if h > 2 and wins != b:
            for q, mask in enumerate(prior.queries):
                p = q % 4
                left = h - 1 - (xy ^ p).bit_count()
                if left < 2:
                    continue
                yes = b & mask
                if not yes or yes == b:
                    continue
                hits = best(yes, p, left)[0] | best(b ^ yes, p, left)[0]
                if hits.bit_count() > wins.bit_count():
                    wins, action = hits, q
                    if wins == b:
                        break
        return wins, action

    def policy(obs):
        b, xy, todo = prior.all, 0, iter(initial)
        while True:
            h = obs.machine.state.steps
            q = next(todo, None)
            if q is None:
                _, q = best(b, xy, h)
            p = q % 4 if q is not None else -deploy(b, targets, xy, h)[1]
            for site, v in enumerate(divmod(p, 2)):
                if obs.machine.state.bits[site] != v:
                    obs = yield set_input(site, v)
            if q is None:
                yield trigger(2 + len(obs.edges))
                return
            xy = p
            obs = yield trigger(2 + q // 4)
            yes = b & prior.queries[q]
            b = yes if obs.last_reading else b ^ yes

    groups = [prior.all]
    xy, h = 0, horizon
    for q in initial:
        mask = prior.queries[q]
        h -= 1 + (xy ^ (q % 4)).bit_count()
        xy = q % 4
        groups = [b & m for b in groups for m in (mask, ~mask) if b & m]
    assert h >= 3
    wins = 0
    for b in groups:
        wins |= best(b, xy, h)[0]
        best.cache_clear()
    return wins, policy


def audit(exe, seed):
    c = Config(8, 12, mixed=True, anchors=1)
    t = generate(c, seed)
    prior = Prior(t.edges, anchors=1)
    targets = prior.targets(t.orders[0])
    fixed, script, count = exhaustive(exe, prior, targets, c.horizon)
    library = choose_script(prior, prior.all, t.edges, t.orders[0], c.horizon)
    baseline = winning(prior, targets, library, "fixed", c.horizon)
    active = winning(prior, targets, (), "greedy", c.horizon)
    initial = prefix(script)
    flexible, policy = continuation(prior, targets, initial, c.horizon)
    assert count == 2091199
    assert baseline.bit_count() <= fixed.bit_count() <= flexible.bit_count()
    assert play(t, policy)[-1].reward == (flexible >> latent_index(t)) & 1
    for mode, order, wins in [("fixed", script, fixed), ("greedy", None, active)]:
        events = play(t, controller, anchors=1, mode=mode, order=order)
        assert events[-1].reward == (wins >> latent_index(t)) & 1
    return {
        "seed": seed,
        "shape": shape(t),
        "draws": prior.all.bit_count(),
        "subsets": count,
        "library": baseline.bit_count(),
        "fixed": fixed.bit_count(),
        "greedy": active.bit_count(),
        "flexible": flexible.bit_count(),
        "prefix": len(initial),
        "flexible_only": (flexible & ~fixed).bit_count(),
        "fixed_not_flexible": (fixed & ~flexible).bit_count(),
        "active_only": (active & ~fixed).bit_count(),
        "fixed_only": (fixed & ~active).bit_count(),
        "script": " ".join(map(str, script)),
    }


def run(exe, root, out, seeds):
    root.mkdir(exist_ok=True, parents=True)
    records = []
    for seed in seeds:
        dest = root / f"{seed}.json"
        if not dest.exists():
            start = perf_counter()
            record = audit(exe, seed)
            record["seconds"] = round(perf_counter() - start, 4)
            record["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            record["child_peak_kib"] = resource.getrusage(
                resource.RUSAGE_CHILDREN
            ).ru_maxrss
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(dest)
        record = json.loads(dest.read_text())
        print(seed, record["seconds"], flush=True)
        records.append(record)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    seeds = range(120000, 120004) if args.smoke else range(330000, 330384)
    run(args.exe, args.root, args.out, seeds)
