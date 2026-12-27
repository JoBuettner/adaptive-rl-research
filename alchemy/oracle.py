"""Privileged finite-inventory ceiling. Never used by a public policy."""
from collections import defaultdict
from functools import lru_cache


def solve(env, monotone=False):
    """Maximize reward over simple paths, allocating finite potions across stones."""
    state = env.game_state
    graph = env._chemistry.graph
    slots = defaultdict(list)
    for p in state.existing_potions():
        slots[int(p.as_index)].append(p.idx)
    start = tuple(tuple(int(x) for x in s.latent) for s in state.existing_stones())
    initial = tuple(len(slots[k]) for k in range(6))

    @lru_cache(None)
    def paths(origin):
        options = [(0, ())]
        baseline = max(0, sum(origin))

        def walk(node, visited, remaining, path):
            score = 15 if sum(node) == 3 else sum(node)
            if score > 0 and (not path or score > baseline):
                options.append((score, path))
            if score == 15:
                return
            src = graph.node_list.get_node_by_coords(list(node))
            for axis, old in enumerate(node):
                color = 2 * axis + int(old < 0)
                if not remaining[color] or (monotone and old > 0):
                    continue
                target = node[:axis] + (-old,) + node[axis+1:]
                if target in visited:
                    continue
                dest = graph.node_list.get_node_by_coords(list(target))
                if graph.edge_list.has_edge(src, dest):
                    remaining[color] -= 1
                    walk(target, visited | {target}, remaining, path + (color,))
                    remaining[color] += 1
        walk(origin, {origin}, list(initial), ())
        return options

    @lru_cache(None)
    def allocate(i, counts):
        if i == len(start):
            return 0, ()
        best = -1
        for reward, path in paths(start[i]):
            left = list(counts)
            for color in path:
                left[color] -= 1
            if min(left) < 0:
                continue
            future, tail = allocate(i+1, tuple(left))
            if reward + future > best:
                best = reward + future
                plan = ((i, path),) + tail if reward else tail
        return best, plan

    total, plan = allocate(0, initial)
    commands = []
    for i, path in plan:
        commands.extend(2 + 13*i + slots[color].pop() for color in path)
        commands.append(1 + 13*i)
    assert len(commands) <= 15
    return total, commands + [0]*(20-len(commands))
