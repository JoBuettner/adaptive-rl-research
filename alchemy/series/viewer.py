"""Generate the portable example from the checked transition tables."""

import json
from pathlib import Path

from .core import catalog, schedule


def build():
    plans = {
        k: [[(r.color, r.targets) for r in schedule(s, k)] for s in range(932000, 932016)]
        for k in (1, 3, 5, 7)
    }
    src = Path(__file__).with_name("viewer.html").read_text()
    return src.replace("PLANS_DATA", json.dumps(plans)).replace(
        "TABLE_DATA", json.dumps(catalog().effects.tolist(), separators=(",", ":"))
    )


if __name__ == "__main__":
    print(build())
