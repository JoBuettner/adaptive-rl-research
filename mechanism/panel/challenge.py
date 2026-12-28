"""Goal-aware fixed experiments. Candidate lists see only public graph distances."""

from collections import deque


def distances(edges, root):
    distance = {root: 0}
    queue = deque([root])
    while queue:
        i = queue.popleft()
        for a, b in edges:
            if i in (a, b):
                j = b if a == i else a
                if j not in distance:
                    distance[j] = distance[i] + 1
                    queue.append(j)
    return distance


def scripts(edges, order):
    left, right = (distances(edges, v) for v in order)
    ranks = []
    for i, (a, b) in enumerate(edges):
        x, y = min(left[a], left[b]), min(right[a], right[b])
        ranks.append((i, min(x, y), x + y, x))
    seen = set()
    for fields in ((0,), (1, 2), (2, 1), (2, 3)):
        indices = [
            v[0]
            for v in sorted(
                ranks, key=lambda row, fields=fields: tuple(row[j] for j in fields)
            )
        ]
        for settings in ((0, 1, 3, 2), (0, 2, 3, 1)):
            for block in (1, 2, 4):
                script = tuple(
                    4 * j + p
                    for start in range(0, 4, block)
                    for j in indices
                    for p in settings[start : start + block]
                )
                if script not in seen:
                    seen.add(script)
                    yield script
