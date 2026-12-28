"""Annotated demonstration. With no flags step by step through mixed case 8."""

import argparse

from mechanism.panel.exact import Census, cases
from mechanism.panel.play import describe, label, play


def demo(case, budget):
    c = Census(True)
    t = list(cases(True, budget))[case]
    print(f"Order {label(t.orders[0])}. Dials start at 00. Budget {budget}.")
    print("READ AB and READ BC test the two dials. A failed production ends the order.")
    print("Each sensor uses a hidden AND, OR or XOR on the two match indicators.")
    print("Both cannot be XOR. Labels have the same calibration on both sensors.")
    print("The controller starts with all 64 possible systems.")
    print()
    belief = c.all
    xy = 0
    for event in play(t, c.policy):
        a = event.action
        site, mode = divmod(a, 3)
        text = describe(t.edges, a)
        if mode < 2:
            xy = mode * 2 + xy % 2 if site == 0 else xy // 2 * 2 + mode
        elif site < 4:
            yes = belief & c.yes[4 * (site - 2) + xy]
            belief = yes if event.reading else belief ^ yes
            text += f" -> {event.reading}"
        else:
            print(
                f"{event.steps_left:2d} left  {text} at {xy:02b}   reward {event.reward}"
            )
            break
        counts = " ".join(
            f"{p:02b}={(m & belief).bit_count()}" for p, m in enumerate(c.answers)
        )
        print(
            f"{event.steps_left:2d} left  {text:<13}   dials {xy:02b}   compatible AC counts  {counts}"
        )
    print()
    print("Evaluator reveals the hidden system after the trial.")
    print(
        "ABC", *t.settings, "   sensors", *(r.op.name for r in t.worlds[0].rules[2:4])
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=int, choices=range(64), default=8)
    p.add_argument("--budget", type=int, choices=range(3, 18), default=9)
    args = p.parse_args()
    demo(args.case, args.budget)
