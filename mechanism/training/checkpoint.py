"""Non-executable Flax data including optimizer, update number and RNG."""

import json
from dataclasses import asdict
from pathlib import Path

from flax import serialization

from mechanism.generator import Config
from mechanism.training.data import bank
from mechanism.training.ppo import Settings, initialize


def save(path, c, cfg, state, key, updates, split, *, deadlines=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    metadata = {
        "world": asdict(c),
        "training": asdict(cfg),
        "updates": updates,
        "split": split,
    }
    (path / "model.msgpack").write_bytes(serialization.to_bytes((state, key)))
    if deadlines is not None:
        metadata["deadlines"] = deadlines
    (path / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load(path):
    path = Path(path)
    meta = json.loads((path / "settings.json").read_text())
    c = Config(**meta["world"])
    cfg = Settings(**meta["training"])
    template = initialize(cfg, bank(c, 0, 1))
    state, key = serialization.from_bytes(
        (template, None), (path / "model.msgpack").read_bytes()
    )
    return c, cfg, state, key, meta["updates"], meta["split"]
