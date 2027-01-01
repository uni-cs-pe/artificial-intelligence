"""Ordenar una pila de panqueques volteando los de arriba, con poca memoria.

Una pila es una tupla de tamaños, de arriba hacia abajo. La única acción es
meter la espátula debajo de los k primeros y voltearlos. Cada volteo cuesta 1.
"""

import statistics

import numpy as np

from astar import astar, zero

STACKS = 30


def successors(stack: tuple[int, ...]) -> list[tuple[tuple[int, ...], int]]:
    return [(stack[:k][::-1] + stack[k:], 1) for k in range(2, len(stack) + 1)]


def gap(stack: tuple[int, ...]) -> int:
    """Uniones entre vecinos que no son de tamaños seguidos. El plato cuenta como el más grande."""
    below = stack[1:] + (len(stack) + 1,)
    return sum(abs(a - b) != 1 for a, b in zip(stack, below))


def random_stack(size: int, seed: int) -> tuple[int, ...]:
    return tuple(int(x) for x in np.random.default_rng(seed).permutation(size) + 1)


def ida_star(start, is_goal, successors, h) -> tuple[list | None, int, int]:
    """A* con profundización iterativa. Devuelve (camino, nodos visitados, vueltas).

    Supone un espacio finito: si no hay solución, termina cuando ningún camino
    sin ciclos quedó cortado por el límite.
    """
    path, visited, rounds = [start], 0, 0
    limit = h(start)

    def visit(cost: float) -> float:
        """Devuelve -1 si llegó a la meta; si no, el menor f que pasó del límite."""
        nonlocal visited
        state = path[-1]
        f = cost + h(state)
        if f > limit:
            return f
        visited += 1
        if is_goal(state):
            return -1
        smallest = float("inf")
        for child, step in successors(state):
            if child not in path:
                path.append(child)
                answer = visit(cost + step)
                if answer == -1:
                    return -1
                smallest = min(smallest, answer)
                path.pop()
        return smallest

    while limit < float("inf"):
        rounds += 1
        answer = visit(0)
        if answer == -1:
            return path, visited, rounds
        limit = answer
    return None, visited, rounds


def beam_search(start, is_goal, successors, h, width: int, max_steps: int = 100) -> list | None:
    """Avanza por capas y en cada una conserva solo los `width` estados con menor h."""
    layer, parent = [start], {start: None}
    for _ in range(max_steps + 1):
        for state in layer:
            if is_goal(state):
                path = [state]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                return path[::-1]
        children = []
        for state in layer:
            for child, _ in successors(state):
                if child not in parent:
                    parent[child] = state
                    children.append(child)
        layer = sorted(children, key=h)[:width]  # sorted es estable: entre iguales, el que entró antes
    return None


def main() -> None:
    example = (3, 1, 4, 2, 5)
    r = astar(example, lambda s: gap(s) == 0, successors, gap)
    print(f"gap{example} = {gap(example)}; volteos: {len(r.path) - 1}")
    print(" -> ".join("".join(map(str, s)) for s in r.path))

    print(f"\nMedianas de {STACKS} pilas al azar")
    print(f"{'n':>2} {'volteos':>8} {'c.u. expande':>13} {'A* expande':>11} {'A* guarda':>10} {'IDA* visita':>12} {'vueltas':>8}")
    for size in (5, 7, 10):
        rows = []
        for seed in range(STACKS):
            start = random_stack(size, seed)
            problem = (start, lambda s: gap(s) == 0, successors)
            r = astar(*problem, gap)
            path, visited, rounds = ida_star(*problem, gap)
            assert len(path) == len(r.path)
            blind = len(astar(*problem, zero).expanded) if size < 8 else float("nan")
            stored = len(set(r.expanded) | {c for s in r.expanded[:-1] for c, _ in successors(s)})
            rows.append((r.cost, blind, len(r.expanded), stored, visited, rounds))
        m = [statistics.median(column) for column in zip(*rows)]
        blind = f"{m[1]:13.0f}" if size < 8 else f"{'-':>13}"
        print(f"{size:2} {m[0]:8.0f} {blind} {m[2]:11.0f} {m[3]:10.0f} {m[4]:12.0f} {m[5]:8.0f}")

    print("\nBeam search con 10 panqueques, las mismas 30 pilas")
    print(f"{'ancho':>5} {'resueltas':>10} {'óptimas':>8} {'volteos de más, peor':>21}")
    best = [astar(random_stack(10, s), lambda x: gap(x) == 0, successors, gap).cost for s in range(STACKS)]
    for width in (1, 3, 10, 100):
        paths = [beam_search(random_stack(10, s), lambda x: gap(x) == 0, successors, gap, width) for s in range(STACKS)]
        extra = [len(p) - 1 - b for p, b in zip(paths, best) if p]
        print(f"{width:5} {len(extra):10} {sum(e == 0 for e in extra):8} {max(extra):21.0f}")


if __name__ == "__main__":
    main()
