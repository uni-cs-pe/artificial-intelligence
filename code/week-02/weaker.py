"""La misma heurística de los panqueques, cada vez con menos información."""

import statistics

from astar import astar, zero
from pancakes import STACKS, gap, random_stack, successors

SIZE = 7


def gap_ignoring(small: int):
    """`gap` sin contar las uniones que tocan a uno de los `small` panqueques más chicos."""
    def h(stack):
        below = stack[1:] + (len(stack) + 1,)
        return sum(abs(a - b) != 1 for a, b in zip(stack, below) if a > small and b > small)
    return h


def measure(size: int = SIZE) -> list[tuple[int, float, float]]:
    """(ignorados, h mediana al inicio, expansiones medianas), de la más informada a h = 0."""
    stacks = [random_stack(size, seed) for seed in range(STACKS)]
    rows = []
    for small in range(size + 1):
        h = gap_ignoring(small)
        expanded = [len(astar(s, lambda x: gap(x) == 0, successors, h).expanded) for s in stacks]
        rows.append((small, statistics.median(map(h, stacks)), statistics.median(expanded)))
    return rows


if __name__ == "__main__":
    best = [astar(random_stack(SIZE, s), lambda x: gap(x) == 0, successors, gap).cost for s in range(STACKS)]
    print(f"{STACKS} pilas de {SIZE}. Costo real, mediana: {statistics.median(best):.0f}")
    print(f"{'ignorados':>9} {'h al inicio':>12} {'A* expande':>11}")
    for small, start, expanded in measure():
        print(f"{small:9} {start:12.1f} {expanded:11.1f}")
