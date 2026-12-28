"""Find the first illustrative test with a strict immediate sacrifice and a reversal."""

import json

from .core import ROOT, catalog, schedule
from .solve import Solver


def explain(g, t, b):
    rows = []
    for a in g.menu[t]:
        parts = g.children(t, b, a)
        now = sum(r for _, r, _ in parts) / b.bit_count()
        later = sum(g.opt(t + 1, s)[0] for s, _, _ in parts) / b.bit_count() + 9
        rows.append({"target": a % 3, "now": now, "later": later, "total": now + later})
    return rows


def find():
    s = Solver(catalog())
    for seed in range(932000, 932064):
        plan = schedule(seed, 5)
        g = s.game(plan)

        def search(t, b, h, g=g, seed=seed, plan=plan):
            a = g.opt(t, b)[1]
            branches = []
            for sub, _, v in g.children(t, b, a):
                rows = explain(g, t + 1, sub)
                winner = max(rows, key=lambda x: x["total"])
                if all(winner["total"] > r["total"] + 1e-8 for r in rows if r != winner):
                    branches.append(
                        {
                            "effect": v,
                            "worlds": sub.bit_count(),
                            "first_world": (sub & -sub).bit_length() - 1,
                            "values": rows,
                            "best": winner["target"],
                            "sacrifice": winner["now"] + 1e-8 < max(r["now"] for r in rows),
                        }
                    )
            if len({r["best"] for r in branches}) > 1 and any(r["sacrifice"] for r in branches):
                return {
                    "seed": seed,
                    "plan": [(r.color, r.targets) for r in plan],
                    "history": h,
                    "action": a % 3,
                    "branches": branches,
                }
            if t < 3:
                for sub, _, v in g.children(t, b, a):
                    found = search(t + 1, sub, h + [(a % 3, v)])
                    if found:
                        return found

        case = search(0, s.full, [])
        if case:
            return case
    raise AssertionError("no reversal")


if __name__ == "__main__":
    case = find()
    print(case)
    (ROOT / "example.json").write_text(json.dumps(case, indent=2) + "\n")
