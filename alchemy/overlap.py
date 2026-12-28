"""Reconstruct the training draws without simulating the learner."""

import csv
import json

import jax
import jax.numpy as j
import numpy as np

from .learn import ROOT, B, draw, load


def main():
    db = load("tables")

    def codes(d):
        return ((d["m"] * 8 + d["s"]) * 109 + d["g"]) * 4 + d["r"]

    @jax.jit
    def training(seed):
        def batch(i):
            key = jax.random.fold_in(jax.random.key(seed), i)
            env, _ = jax.random.split(key)
            return codes(draw(env, db, B))

        return jax.vmap(batch)(j.arange(1500))

    val = load("audit")
    test = np.asarray(codes(val))
    with (ROOT / "audit.csv").open() as f:
        rows = list(csv.DictReader(f))
    difficulty = np.asarray(db["difficulty"][val["g"]])
    result = {}
    for seed in range(41, 44):
        tr = np.asarray(training(seed)).ravel()
        seen = np.isin(test, tr)
        part = [r for r in rows if int(r["fit"]) == seed]
        assert [int(r["world"]) for r in part] == val["seeds"].tolist()
        scores = np.array([int(r["play_total"]) for r in part])
        gain = scores - np.array([int(r["reset_total"]) for r in part])
        groups = {}
        for label, group in [("seen", seen), ("new", ~seen)]:
            for level in range(4):
                sel = group & (difficulty == level)
                if sel.any():
                    groups[f"{label}_{level}"] = [
                        int(sel.sum()),
                        float(scores[sel].mean()),
                        float(gain[sel].mean()),
                    ]
        result[seed] = {
            "by_count": groups,
            "new_gain": float(gain[~seen].mean()),
            "seen_gain": float(gain[seen].mean()),
            "train_distinct": len(np.unique(tr)),
            "overlap_worlds": int(seen.sum()),
            "overlap_distinct": len(np.unique(test[seen])),
        }
    print(result)
    (ROOT / "overlap.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
