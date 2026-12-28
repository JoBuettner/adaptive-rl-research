"""Pack development scores and recompute matched contrasts from raw decisions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from mechanism.panel.fit_matched import ARMS, SEEDS
from mechanism.panel.lessons import BUDGETS, SIZE, partition
from mechanism.panel.pressure import write
from mechanism.panel.results import paired, read


def branching(trace):
    """Minimum fraction incompatible with one list per layout, allowing stops."""
    covered = 0
    for layout in trace:
        counts = Counter()
        for row in layout.tolist():
            queries = tuple(a for a in row if 0 <= a < 20)
            counts[queries] += 1
        covered += max(
            sum(counts[plan[:j]] for j in range(len(plan) + 1)) for plan in counts
        )
    return 1 - covered / (trace.shape[0] * trace.shape[1])


def collect(root, dest):
    ids = partition()[1]
    fits, training, metrics = [], [], []
    packed = {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = root / f"{arm}-{seed}"
            r = json.loads((folder / "run.json").read_text())
            assert (r["arm"], r["seed"]) == (arm, seed)
            key = {"arm": arm, "seed": seed}
            training.extend({**key, **c} for c in r["curve"])
            fits.append(
                {
                    **key,
                    "updates": r["updates"],
                    "batch": r["batch"],
                    "train_s": r["train_seconds"],
                    "score_s": r["seconds"],
                    "train_kib": r["train_kib"],
                    "score_kib": r["peak_kib"],
                }
            )
            for h in BUDGETS:
                with np.load(folder / f"{h}.npz") as data:
                    row = {**key, "budget": h}
                    for col in ("win", "ideal", "steps", "reads"):
                        x = data[col]
                        assert x.shape == (32, SIZE)
                        row["full_" + col] = float(x.mean())
                        row[col] = float(x[:, ids].mean())
                        if arm.startswith("adaptive"):
                            row["donor_" + col] = float(data["donor_" + col].mean())
                        else:
                            row["donor_" + col] = ""
                    for col in ("win", "ideal", "donor_win", "donor_ideal"):
                        if col in data:
                            x = (
                                data[col]
                                if col.startswith("donor")
                                else data[col][:, ids]
                            )
                            assert x.shape == (32, 512)
                            packed[f"{arm}-{seed}-{h}-{col}"] = np.packbits(
                                x, axis=1, bitorder="little"
                            )
                    trace = data["trace"][:, ids]
                    row["branching"] = branching(trace)
                    row["middle"] = float(((trace >= 8) & (trace < 12)).any(-1).mean())
                    metrics.append(row)
    write(dest / "fits.csv", fits)
    write(dest / "training.csv", training)
    write(dest / "scores.csv", metrics)
    with (dest / "paired.npz").open("xb") as f:
        np.savez_compressed(f, **packed)


def interval(a, b):
    """Average layouts within latent assignment. Never treat fits as new systems."""
    d = a.astype(float) - b
    by_id = d.mean((0, 1))
    by_layout = d.mean((0, 2))
    return {
        "a": a.mean(),
        "b": b.mean(),
        "difference": d.mean(),
        "seed_half": paired(d.mean((1, 2)), 3.182)[1] if len(a) == 4 else "",
        "assignment_half": paired(by_id, 1.96)[1],
        "min_layout": by_layout.min(),
        "max_layout": by_layout.max(),
        "gains": np.mean(d > 0),
        "losses": np.mean(d < 0),
    }


def lookup(rows, h, name, col):
    selected = [r for r in rows if int(r["budget"]) == h and r["planner"] == name]
    assert [int(r["layout"]) for r in selected] == list(range(32))
    data = b"".join(int(r[col + "_mask"], 16).to_bytes(64, "little") for r in selected)
    return np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little").reshape(
        1, 32, 512
    )


def effects(dest):
    rows = read(dest / "transcripts.csv")
    with np.load(dest / "paired.npz") as packed:
        for h in BUDGETS:

            def neural(arm, metric="win", h=h):
                return np.stack(
                    [
                        np.unpackbits(
                            packed[f"{arm}-{seed}-{h}-{metric}"],
                            axis=1,
                            bitorder="little",
                        )
                        for seed in SEEDS
                    ]
                )

            def contrast(name, a, b, h=h):
                return {"budget": h, "contrast": name, **interval(a, b)}

            for suffix in ("", "_ideal", "_clone"):
                a = "adaptive" + suffix
                b = "fixed" + suffix
                yield contrast(a + "-vs-" + b, neural(a), neural(b))
                yield contrast(a + "-vs-donor", neural(a), neural(a, "donor_win"))
                if suffix != "_ideal":
                    yield contrast(
                        a + "-vs-" + b + "-rescored",
                        neural(a, "ideal"),
                        neural(b, "ideal"),
                    )
                    yield contrast(
                        a + "-vs-donor-rescored",
                        neural(a, "ideal"),
                        neural(a, "donor_ideal"),
                    )
            for arm in (
                "fixed",
                "adaptive",
                "fixed_clone",
                "adaptive_clone",
                "decoder",
            ):
                yield contrast(arm + "-readout-gap", neural(arm, "ideal"), neural(arm))
            for base in ("fixed", "adaptive"):
                yield contrast(
                    base + "-assisted-vs-joint", neural(base + "_ideal"), neural(base)
                )
                yield contrast(
                    base + "-assisted-vs-rescored",
                    neural(base + "_ideal"),
                    neural(base, "ideal"),
                )
            for col in ("win", "ideal", "teacher"):
                yield contrast(
                    "lookup-" + col,
                    lookup(rows, h, "adaptive", col),
                    lookup(rows, h, "fixed", col),
                )
            yield contrast(
                "supplied-vs-joint-fixed", neural("decoder"), neural("fixed")
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, help="Raw score folders. Omit to use the packed results."
    )
    p.add_argument("--out", type=Path, default=Path("results/baselines"))
    args = p.parse_args()
    if args.root:
        collect(args.root, args.out)
    rows = list(effects(args.out))
    if args.root:
        write(args.out / "effects.csv", rows)
    for r in rows:
        print(
            r["budget"],
            r["contrast"],
            *(
                f"{r[k] * 100:.2f}" if r[k] != "" else "-"
                for k in ("a", "b", "difference", "seed_half", "assignment_half")
            ),
        )
