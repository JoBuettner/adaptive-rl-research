"""Mechanism-specific controls for joint inference and purposeful experiments."""

import csv
import sys
from pathlib import Path

from mechanism.panel.exact import Census, cases
from mechanism.panel.play import play
from mechanism.types import trigger


def decode(c, events):
    """Repeat the production decision with the given prior, holding evidence fixed."""
    belief = c.all
    xy = 0
    at_stop = (belief, xy, events[0].steps_left)
    for e in events:
        site, mode = divmod(e.action, 3)
        if mode < 2:
            xy = mode * 2 + xy % 2 if site == 0 else xy // 2 * 2 + mode
        elif e.action != trigger(4):
            q = (site - 2) * 4 + xy
            yes = belief & c.yes[q]
            belief = yes if e.reading else belief ^ yes
            if not belief:
                raise ValueError("history impossible under the prior")
            at_stop = (belief, xy, e.steps_left - 1)
    b, p, h = at_stop
    return max(c.guesses(b, p), key=lambda pair: pair[0][h])[1]


def study(folder):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "link.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["mixed", "budget", "case", "shared", "untied", "untied_decode"]
        )
        for mixed in (False, True):
            shared = Census(mixed)
            untied = Census(mixed, independent=True)
            for h in range(3, 18):
                for i, t in enumerate(cases(mixed, h)):
                    events = play(t, shared.policy)
                    target = t.settings[0] * 2 + t.settings[2]
                    assert (decode(shared, events) == target) == events[-1].reward
                    writer.writerow(
                        [
                            int(mixed),
                            h,
                            i,
                            events[-1].reward,
                            play(t, untied.policy)[-1].reward,
                            int(decode(untied, events) == target),
                        ]
                    )
    with (folder / "choice.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "AB_reading",
                "remaining",
                "cases",
                "read_BC",
                "best_other",
                "x0",
                "x1",
                "y0",
                "y1",
                "AB",
                "BC",
                "produce",
            ]
        )
        c = Census(True)
        for reading, b in enumerate((c.all ^ c.yes[0], c.yes[0])):
            values = c.first(b)
            for h in range(1, 17):
                options = [v[h] for v in values]
                writer.writerow(
                    [
                        reading,
                        h,
                        b.bit_count(),
                        options[5],
                        max(options[:5] + options[6:]),
                        *options,
                    ]
                )


if __name__ == "__main__":
    study(Path(sys.argv[1]))
