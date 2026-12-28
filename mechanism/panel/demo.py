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


def long_pair():
    """Two M16 systems with a common sweep and a single changed result at step 9."""
    from mechanism.panel.bounds import path
    from mechanism.panel.continuation import controller, planner
    from mechanism.panel.core import Config, build
    from mechanism.panel.prior import Prior, assignments, deploy

    edges = path((0,) * 5)
    c = Config(6, 15, mixed=True, anchors=2, topology="path")
    prior = Prior(edges, anchors=2)
    order = (0, 5)
    targets = prior.targets(order)
    best = planner(prior, targets, c.horizon)
    examples = []
    for case in (0, 828):
        bits = tuple((case >> j) & 1 for j in range(6))
        gates = list(assignments(5, True, 2))[case // 64]
        trial = build(c, edges, (order,), bits, gates)
        log = []
        b, xy = prior.all, 0
        events = play(trial, controller, anchors=2, cached=best)
        for i, e in enumerate(events, 1):
            site, mode = divmod(e.action, 3)
            if mode < 2:
                xy = mode * 2 + xy % 2 if site == 0 else xy // 2 * 2 + mode
            else:
                test = targets[xy] if site == 7 else prior.queries[4 * (site - 2) + xy]
                b &= test if e.reading else ~test
            log.append(
                [describe(edges, e.action), f"{xy:02b}", e.reading, b.bit_count()]
            )
            if i == 9:
                assert xy == 3 and e.steps_left == 7
                values = {"Deliver": deploy(b, targets, xy, 6)[0]}
                for q, mask in enumerate(prior.queries):
                    p = q % 4
                    h = 6 - 1 - (p ^ xy).bit_count()
                    yes = b & mask
                    if yes and yes != b:
                        name = f"{label(edges[q // 4])} at {p:02b}"
                        values[name] = sum(int(best(v)[p, h]) for v in (yes, b ^ yes))
                assert max(values.values()) == best(b)[xy, 6]
        examples.append(
            {
                "steps": log,
                "values": values,
                "bits": "".join(map(str, bits)),
                "gates": " ".join(g.name for g in gates),
            }
        )
    return examples


def longer():
    print("Order AF. Instruments AB BC CD DE EF. Two use AND or OR, three use XOR.")
    print("Dials start at 00. Every action costs one of 15 steps. No retries.")
    for case in long_pair():
        print("\nStep  Action       Dials  Result   Compatible systems")
        for i, (action, xy, value, count) in enumerate(case["steps"], 1):
            result = "-" if value < 0 else str(value)
            print(f"{i:4d}  {action:12} {xy:>3}   {result:>4}     {count:5}")
            if i == 9:
                print(
                    "      Wins if we commit to the next test and then plan optimally"
                )
                for name, wins in sorted(case["values"].items(), key=lambda p: -p[1])[
                    :2
                ]:
                    print(f"      {name} wins {wins}/{count}")
        print(
            "After delivery, reveal ABCDEF",
            case["bits"],
            "and instruments",
            case["gates"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=int, choices=range(64), default=8)
    p.add_argument("--budget", type=int, choices=range(3, 18), default=9)
    p.add_argument(
        "--long", action="store_true", help="Compare the six-label, 15-action pair"
    )
    args = p.parse_args()
    if args.long:
        longer()
    else:
        demo(args.case, args.budget)
