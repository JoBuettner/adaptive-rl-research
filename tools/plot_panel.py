"""Rebuild the six-label comparison from the three exact censuses."""

import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "results/adaptation" / name).open() as f:
        return list(csv.DictReader(f))


def points():
    bounds = read("frontier/bounds.csv")
    middle = read("frontier/middle.csv")
    depth = [
        r
        for r in read("structure/depth.csv")
        if r["labels"] == "6" and r["anchors"] == "2"
    ]
    for h in range(8, 21):

        def rate(rows, column, h=h):
            return 100 * mean(
                int(r[column]) / int(r["draws"])
                for r in rows
                if int(r.get("budget", h)) == h
            )

        yield (
            h,
            (
                rate(depth, "adaptive"),
                rate(depth, "two_stage"),
                rate(middle, f"h{h}"),
                rate(bounds, "exact_fixed"),
            ),
        )


def draw():
    curves = dict(points())
    ink, muted = "#163231", "#516966"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="456" viewBox="0 0 1060 456">',
        "<title>Success by deadline on the six-label path with two absolute instruments.</title>",
        "<desc>At fifteen actions, adaptive selection after a sweep reaches 85.62%, one revision reaches 76.91%, the optimum without the middle instrument reaches 69.01%, and a fixed experiment list reaches 67.81%.</desc>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, label, size=15, color=ink, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{label}</text>'
        )

    def line(x, y, x2, y2, color="#d8e3de", width=1, dash="none"):
        out.append(
            f'<path d="M{x} {y}L{x2} {y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def x(h):
        return 88 + (h - 8) * 46

    def y(v):
        return round(387 - v * 2.88, 2)

    text(32, 40, "How much does revising the next experiment help?", 25, ink, 700)
    text(
        32,
        69,
        "Success across 81,920 cases per deadline  ·  Six labels A–F  ·  Two absolute instruments  ·  One order",
        16,
        muted,
    )
    out.append(
        f'<rect x="{x(15) - 17}" y="90" width="34" height="331" rx="8" fill="#fff1ce"/>'
    )
    for v in range(0, 101, 20):
        line(x(8), y(v), x(20), y(v))
        text(74, y(v) + 5, f"{v}%", 14, muted, anchor="end")
    for h in curves:
        text(x(h), 411, h, 14, ink, 700 if h == 15 else 400, "middle")
    text(x(14), 441, "Actions available", 15, muted, anchor="middle")
    out.append('<rect x="665" y="95" width="375" height="302" rx="12" fill="#f3f7f5"/>')
    text(686, 129, "At 15 actions", 19, ink, 700)
    names = (
        ("Adaptive after sweep", "#007665", "none"),
        ("One revision after sweep", "#4859a2", "10 4"),
        ("Best without CD", "#a84322", "3 4"),
        ("Best fixed list", "#465861", "9 3 2 3"),
    )
    for k, (label, color, dash) in reversed(list(enumerate(names))):
        coords = " ".join(f"{x(h)},{y(scores[k])}" for h, scores in curves.items())
        out.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3.5" stroke-dasharray="{dash}" stroke-linejoin="round"/>'
        )
        if k != 3:
            out.append(
                f'<circle cx="{x(15)}" cy="{y(curves[15][k])}" r="5" stroke="white" fill="{color}" stroke-width="1.5"/>'
            )
        pos = 175 + 46 * k
        line(686, pos - 5, 713, pos - 5, color, 3.5, dash)
        text(722, pos, label, 15, ink)
        text(1021, pos, f"{curves[15][k]:.2f}%", 16, color, 700, "end")
    line(686, 338, 1021, 338)
    text(686, 365, "Blind delivery succeeds 25% of the time.", 15, muted)
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "reports/panel-path.svg").write_text(draw())
