"""Fresh natural draws, controlled openings and held-out combinations."""

import csv
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("scratch/acquire")


def generate():
    from .control import simulate
    from .tables import seed_draw

    db = dict(np.load("scratch/chem/tables.npz"))
    seeds = np.arange(901000, 903048)
    parts = zip(*(seed_draw(int(s), db) for s in seeds))
    worlds = {k: np.array(v, np.int32) for k, v in zip("msgrxc", parts, strict=True)}
    refs = []
    for i, seed in enumerate(seeds):
        r = np.random.RandomState(seed)
        m = r.randint(48)
        r.randint(8)
        r.choice(109, p=db["prior"])
        r.choice(4)
        colors = []
        for t in range(10):
            assert np.array_equal(r.randint(8, size=3), worlds["x"][i, t])
            colors.append(db["colors"][m, r.randint(6, size=12)].tolist())
        refs.append(
            [sum(simulate(db, worlds, i, mode, colors)[0]) for mode in ("reactive", "carry")]
        )
    np.savez(ROOT / "field.npz", **worlds, seeds=seeds, refs=np.asarray(refs))


def contrast(y):
    return [float(y.mean()), float(1.96 * y.std(ddof=1) / np.sqrt(len(y)))]


def summarize(rows):
    results = {}
    seeds = sorted({r["fit"] for r in rows})
    for group in seeds + ["all", "withheld", "other", *["count" + str(n) for n in range(4)]]:
        part = [
            r
            for r in rows
            if r["fit"] == group
            or group == "all"
            or (group == "withheld" and r["held"])
            or (group == "other" and not r["held"])
            or group == "count" + str(r["difficulty"])
        ]
        n = len({r["seed"] for r in part})
        cols = {
            k: np.array([r[k] for r in part], float).reshape(-1, n).mean(0)
            for k in part[0]
            if k not in ("fit", "seed", "rule", "curve")
        }
        out = {k: float(v.mean()) for k, v in cols.items()}
        for k in ("reactive", "carry", "reset", "swap", "blank", "yoked"):
            out["over_" + k] = contrast(cols["play"] - cols[k])
        for k in ("early", "later", "pairs"):
            out[k + "_gain"] = contrast(cols[k] - cols["forced_" + k])
        out["draws"] = n
        out["unique_rules"] = len({r["rule"] for r in part})
        results[group] = out
    return results


def audit():
    import jax
    import jax.numpy as j

    from .episodic import B, draw, load, rollout

    start = time.perf_counter()
    db = load("tables")

    def simulate(params, d, key):
        dk, ek = jax.random.split(key)
        other = draw(dk, db, B)
        alternate = dict(d, m=other["m"], g=other["g"])
        donor = rollout(params, db, alternate, ek)
        results = {
            mode: rollout(params, db, d, ek, mode) for mode in ["play", "reset", "swap", "blank"]
        }
        results["yoked"] = rollout(params, db, d, ek, forced=donor[3][:4])
        return {
            k: (r[3], r[5], r[6], j.take_along_axis(r[1], r[3][..., None], axis=-1).all())
            for k, r in results.items()
        }

    run = jax.jit(simulate)
    worlds = dict(np.load(ROOT / "field.npz"))
    rows = []
    for fit in (61, 62, 63):
        p = dict(np.load(ROOT / f"p{fit}.npz"))
        for lo in range(0, len(worlds["m"]), B):
            d = {k: v[lo : lo + B] for k, v in worlds.items()}
            key = jax.random.fold_in(jax.random.key(fit + 91000), lo)
            results = jax.device_get(run(p, d, key))
            normal = results["play"][0]
            signs = np.argsort(np.asarray(db["colors"])[d["m"]], axis=1) % 2
            batch = [
                {
                    "fit": fit,
                    "seed": int(s),
                    "difficulty": int(db["difficulty"][d["g"][i]]),
                    "held": int((d["m"][i] + d["g"][i]) % 4 == 0),
                    "rule": "-".join(str(d[k][i]) for k in "msgr"),
                    "reactive": int(d["refs"][i, 0]),
                    "carry": int(d["refs"][i, 1]),
                }
                for i, s in enumerate(d["seeds"])
            ]
            for name, (a, r, delta, ok) in results.items():
                assert ok
                assert np.array_equal(normal[0], a[0])
                if name in ("reset", "swap"):
                    assert np.array_equal(normal[:15], a[:15])
                scores = r.T.reshape(B, 10, 15).sum(2).astype(int)
                used = (a != 21) & (a % 7 != 6)
                first = (used.reshape(10, 15, B).cumsum(axis=1).reshape(-1, B) == 1) & used
                sign = signs[np.arange(B), np.minimum(5, a % 7)]
                pairs = [
                    len(set(a[:4, i][used[:4, i] & (delta[:4, i] != 0)] % 7 // 2)) for i in range(B)
                ]
                if lo == 0:
                    np.savez(
                        ROOT / f"replay-{fit}-{name}.npz",
                        seeds=d["seeds"][:3],
                        moves=a.T.reshape(B, 10, 15)[:3],
                        scores=scores[:3],
                    )
                for i, row in enumerate(batch):
                    row[name] = int(scores[i].sum())
                    if name in ("play", "yoked"):
                        prefix = "" if name == "play" else "forced_"
                        row[prefix + "early"] = int(scores[i, 0])
                        row[prefix + "later"] = int(scores[i, 1:].sum())
                        row[prefix + "pairs"] = pairs[i]
                    if name == "play":
                        row["curve"] = " ".join(map(str, scores[i]))
                        row["used"] = int(used[:, i].sum())
                        row["first_good"] = int((first[15:, i] * sign[15:, i]).sum())
                        row["first_used"] = int(first[15:, i].sum())
                    if name == "yoked":
                        row["changed"] = int(np.any(normal[:4, i] != a[:4, i]))
            rows.extend(batch)
            if fit == 61:
                np.save(ROOT / f"trace-{lo}.npy", normal.T)
    with (ROOT / "field.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    totals = summarize(rows)
    totals["seconds"] = time.perf_counter() - start
    totals["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (ROOT / "field.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(totals["all"])


if __name__ == "__main__":
    if "--generate" in sys.argv:
        generate()
    else:
        audit()
