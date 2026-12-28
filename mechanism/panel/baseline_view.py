"""Generate an offline comparison from recorded CSVs using the standard library."""

import json
from pathlib import Path

from mechanism.panel.results import read


def render(root):
    data = {}
    for name in ("curves", "scores", "effects", "exposure"):
        data[name] = read(root / f"{name}.csv")
    source = Path(__file__).with_name("baselines.html").read_text()
    return source.replace(
        "/*DATA*/", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    )


if __name__ == "__main__":
    print(render(Path("results/baselines")))
