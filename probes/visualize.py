"""Write a self-contained, offline reader for the finite experiment certificates."""
import json
from pathlib import Path

from probes import gates, exact


def render():
    curves = gates.results()
    schedule = curves["all"][8]["schedule"]
    worlds = []
    for world in gates.WORLDS:
        a, (b, c), rule = world
        inner = "AND" if rule == "OR" else "OR"
        worlds.append(dict(label=f"{a} {rule} ({b} {inner} {c})",
                           response={q: gates.lights(world, q) for q in gates.PAIRS + gates.TRIPLES},
                           plan=[q for q, _, _ in gates.trace(world, 8, True)]))
    data = dict(worlds=worlds, curves=curves, fixed=schedule, targets=gates.TRIPLES,
                online=exact.results()["online"])
    template = Path(__file__).with_name("explorer.html").read_text()
    return template.replace("/*DATA*/", json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    print(render())
