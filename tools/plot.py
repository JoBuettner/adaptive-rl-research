"""Rebuild reports/evidence.svg from the two summary files, standard library only."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
v1 = json.loads((ROOT / 'results/v1/summary.json').read_text())
follow = json.loads((ROOT / 'results/ticket/ticket.json').read_text())['results']
ink, grid, blue, red = '#17324a', '#dae3ea', '#006d77', '#a23b20'
doc = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="360" viewBox="0 0 950 360">',
       '<title>Six-station Relay. Retained memory improves returns. Cheap and costly inspections have opposite net effects.</title>',
       '<rect width="100%" height="100%" fill="white"/>',
       '<g font-family="DejaVu Sans, sans-serif">']


def text(x, y, string, size=13, color=ink, align='start', weight='normal'):
    doc.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
               f'font-weight="{weight}" fill="{color}">{escape(str(string))}</text>')


def line(x, y, end_x, end_y, color=grid, width=1):
    doc.append(f'<path d="M{x} {y} L{end_x} {end_y}" stroke="{color}" stroke-width="{width}"/>')


def point(x, y, color, radius):
    doc.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>')


text(24, 32, 'Does memory help?', 18, weight='bold')
text(24, 56, 'Held-out combinations · mean net points per order')
for i in range(0, 9, 2):
    y = 287 - 25*i
    line(52, y, 405, y)
    text(40, y+5, i, align='end')
for j in range(12):
    text(52+32*j, 310, j+1, align='middle')
text(228, 338, 'Order', align='middle')
for name, color in [('active', blue), ('reset', red)]:
    curve = v1['6-odd']['curves'][name]
    for j, score in enumerate(curve):
        x, y = 52+32*j, 287-25*score
        if j:
            line(x-32, 287-25*curve[j-1], x, y, color, 3)
        point(x, y, color, 3.5)
    text(414, y+4, name, 13, color, weight='bold')
line(480, 25, 480, 335)
text(508, 32, 'Is the first reading worth its ticket?', 18, weight='bold')
text(508, 56, 'Read minus skip · net points over 12 orders')
for i in (-2, -1, 0, 1):
    x = 817 + 91*i
    line(x, 90, x, 287, ink if i == 0 else grid)
    text(x, 310, i, align='middle')
for case, label, y, color in [('pair', 'Fee 1 · two unknown stations', 96, blue),
                              ('depot', 'Fee 5 · depot to station 1', 209, red)]:
    text(508, y, label, 14, color, weight='bold')
    for split, word in [('even', 'Familiar'), ('odd', 'Held out')]:
        y += 33
        text(508, y+4, word)
        obs = follow[f'6-{split}-{case}']['read-skip']
        low, center, high = (817 + 91*obs[k] for k in ('low', 'mean', 'high'))
        line(low, y, high, y, color, 3)
        for end in (low, high):
            line(end, y-5, end, y+5, color, 2)
        point(center, y, color, 5)
text(754, 338, 'Paired means with 95% world intervals', align='middle')
doc.append('</g></svg>')
(ROOT / 'reports/evidence.svg').write_text('\n'.join(doc)+'\n')
