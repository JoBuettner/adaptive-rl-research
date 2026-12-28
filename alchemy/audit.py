"""Paired history and opening interventions. Only the evaluator sees chemistry."""

import csv
import json
import resource
import sys
import time

import jax
import numpy as np

from .learn import ROOT, B, draw, load, rollout


def check_run(result):
    _, valid, _, a, _, _, _, _, _ = result
    assert np.take_along_axis(np.asarray(valid), np.asarray(a)[..., None], axis=-1).all()


def stats(result, signs):
    check_run(result)
    _, _, _, a, _, _, rewards, _, delta = result
    a, delta = np.asarray(a), np.asarray(delta)
    n = a.shape[1]
    scores = np.asarray(rewards).T.reshape(n, 10, 15).sum(2).astype(int)
    used = (a != 21) & (a % 7 != 6)
    sign = signs[np.arange(n), np.minimum(5, a % 7)]
    first = (used.reshape(10, 15, n).cumsum(axis=1).reshape(-1, n) == 1) & used
    known = np.zeros((n, 3), bool)
    avoidable = np.zeros(n, int)
    for t in range(len(a)):
        pair = np.minimum(a[t] % 7 // 2, 2)
        avoidable += used[t] & known[np.arange(n), pair] & (sign[t] == 0)
        known[np.arange(n), pair] |= used[t] & (delta[t] != 0)
        if t == 3:
            pairs = known.sum(1)
    return {
        "total": scores.sum(1),
        "first": scores[:, 0],
        "later": scores[:, 1:].sum(1),
        "last": scores[:, -1],
        "potions": used.sum(0),
        "declines": (delta == -1).sum(0),
        "known_bad": avoidable,
        "opening_pairs": pairs,
        "first_good": (first[15:] * sign[15:]).sum(0),
        "first_used": first[15:].sum(0),
    }, scores


def evaluate(smoke=False):
    start = time.perf_counter()
    db = load("tables")

    def simulate(params, d, key):
        dk, ek, mk = jax.random.split(key, 3)
        normal = rollout(params, db, d, ek)
        other = draw(dk, db, B)
        alternate = dict(d, m=other["m"], g=other["g"])
        donor = rollout(params, db, alternate, ek)
        replaced = rollout(params, db, other, mk)
        return {
            "play": normal,
            "reset": rollout(params, db, d, ek, "reset"),
            "replace": rollout(params, db, d, ek, "replace", boundary=replaced[7][::15]),
            "yoked": rollout(params, db, d, ek, forced=donor[3][:4]),
        }

    run = jax.jit(simulate)
    worlds = load("dev" if smoke else "audit")
    rows = []
    for seed in [23] if smoke else [41, 42, 43]:
        p = load(f"p{seed}")
        for lo in range(0, len(worlds["seeds"]), B):
            d = {k: v[lo : lo + B] for k, v in worlds.items()}
            key = jax.random.fold_in(jax.random.key(seed + 9000), lo)
            results = run(p, d, key)
            actions = np.asarray(results["play"][3])
            signs = np.argsort(np.asarray(db["colors"][d["m"]]), axis=1) % 2
            batch = [
                {
                    "fit": seed,
                    "world": int(s),
                    "difficulty": int(g),
                    "rules": "-".join(str(int(d[k][i])) for k in "msgr"),
                }
                for i, (s, g) in enumerate(zip(d["seeds"], db["difficulty"][d["g"]]))
            ]
            for name, result in results.items():
                act = np.asarray(result[3])
                assert np.array_equal(
                    actions[: 1 if name == "yoked" else 15], act[: 1 if name == "yoked" else 15]
                )
                data, scores = stats(result, signs)
                if lo == 0:
                    np.savez(
                        ROOT / f"replay-{seed}-{name}.npz",
                        seeds=d["seeds"][:3],
                        moves=act.T.reshape(B, 10, 15)[:3],
                        scores=scores[:3],
                    )
                for i, row in enumerate(batch):
                    row.update({name + "_" + k: int(v[i]) for k, v in data.items()})
                    row[name + "_curve"] = " ".join(map(str, scores[i]))
                    if name == "yoked":
                        row["changed"] = int(np.any(actions[:4, i] != act[:4, i]))
            rows.extend(batch)
        print(seed, len(rows), time.perf_counter() - start, flush=True)
    tag = "smoke" if smoke else "audit"
    with (ROOT / f"{tag}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    totals = summarize(rows)
    totals["seconds"] = time.perf_counter() - start
    totals["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (ROOT / f"{tag}.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(totals["average"])


def summarize(rows):
    results = {}
    seeds = sorted({r["fit"] for r in rows})
    for seed in seeds + ["average"]:
        part = [r for r in rows if seed == "average" or r["fit"] == seed]
        n = len({r["world"] for r in part})

        def get(name, part=part, n=n):
            return np.array([r[name] for r in part], float).reshape(-1, n).mean(0)

        def contrast(a, b, get=get, n=n):
            y = get(a) - get(b)
            return [float(y.mean()), float(1.96 * y.std(ddof=1) / np.sqrt(n))]

        metrics = {
            k: float(get(k).mean())
            for k in part[0]
            if k not in ("rules", "fit", "world", "difficulty") and not k.endswith("_curve")
        }
        for mode in ("reset", "replace", "yoked"):
            for var in ["total", "first", "later", "opening_pairs"]:
                metrics["vs_" + mode + "_" + var] = contrast("play_" + var, mode + "_" + var)
        metrics["levels"] = {
            str(i): float(np.mean([r["play_total"] for r in part if r["difficulty"] == i]))
            for i in range(4)
        }
        metrics["n"] = n
        metrics["unique"] = len({r["rules"] for r in part})
        results[seed] = metrics
    return results


if __name__ == "__main__":
    evaluate("--smoke" in sys.argv)
